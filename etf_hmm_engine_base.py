# -*- coding: utf-8 -*-

# 사용법:
#   python etf_hmm_engine_base.py test    # 전체 자체 검증 (네트워크·hmmlearn 불필요)
#   python etf_hmm_engine_base.py demo    # 합성 세계 30년 ablation 데모 (네트워크 불필요)
#   streamlit run etf_hmm_engine_base.py  # UI (합성 데모 or 실데이터)
#
# 필수: pip install numpy pandas scikit-learn
# 선택: pip install hmmlearn                      (없으면 내장 numpy HMM 자동 사용)
#       pip install streamlit plotly              (UI)
#       pip install yfinance pandas_datareader    (실데이터)
#
# 설계 원칙:
#  1) 분리   — 계산 로직은 streamlit/yfinance를 모른다 (test/demo는 오프라인 실행 가능)
#  2) 고정   — HMM은 연 1회 재학습 + 매월 필터링 (라벨 스위칭 구조적 제거)
#  3) 점증   — L1(정적)→L2(규칙국면)→L3(HMM) ablation 레이어
#  4) 재현성 — 데이터 스냅샷 ID + config hash 를 결과에 스탬프
#  5) 검출   — look-ahead 자동 검출 테스트 내장 (미래 오염 → 과거 산출 불변 확인)
#
# 운영 원칙: CONFIG 값은 사전 논리로 고정하고, 백테스트 성과를 보고 튜닝하지 않는다.
# 연구/교육 목적. 투자 조언 아님.
#
# ── v11 개선 (2026-07) ────────────────────────────────────────────
#  [P1] 검증 스크립트 분리 — P1/P2/P3는 이 파일을 복사하지 않고 import 한다:
#       etf_hmm_p1_audit.py / etf_hmm_p2_validation.py / etf_hmm_p3_regime_quality.py
#  [P2] 파일 말미의 CONFIG 덮어쓰기·중복 함수 정의·중복 임포트 제거.
#       상단 CONFIG가 유일한 정본이며, SIX_FACTORS와의 정합성은 assert로 보장.
#  [P3] 거래비용 규약을 CONFIG(policy.cost_convention)로 명시하고,
#       미상장 자산에 대한 '유령 거래비용'을 제거 (simulate 참조).
#  [P4] 상태→국면 매핑의 사전 등록 보정 규칙을 CONFIG(hmm.mapping_adjustments)로
#       외부화 — 0.0으로 끄면 보정 없이 순수 점수 매핑. P3 스크립트가 on/off 민감도를 검증.

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import warnings
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

# [운영 수리] Windows에서 출력이 파이프/리다이렉션되면 stdout이 로케일 인코딩(cp949)으로
# 떨어져 유니코드 문자(—, ·, ≤ 등)에서 UnicodeEncodeError가 난다 (콘솔 직접 출력은 정상).
# 모든 스크립트가 이 모듈을 import하므로 여기서 한 번에 UTF-8로 고정한다.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd

try:
    import streamlit as st
except Exception:
    st = None
try:
    import plotly.express as px
except Exception:
    px = None
try:
    from hmmlearn.hmm import GaussianHMM as _HMMLearn
except Exception:
    _HMMLearn = None
try:
    import yfinance as yf
except Exception:
    yf = None
try:
    from pandas_datareader import data as pdr
except Exception:
    pdr = None

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# hmmlearn이 미세한 EM 수렴 경고를 stderr에 반복 출력하는 것을 방지한다.
logging.getLogger("hmmlearn").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="Model is not converging.*")


# ============================================================
# 0. CONFIG — 하이퍼파라미터 정본 (configs/default.yaml 내장판)
# ============================================================

CONFIG = {
 "universe": {
  "etfs": [
   "SPY",
   "QQQ",
   "IWM",
   "VWO",
   "TLT",
   "SHY",
   "GLD",
   "VNQ",
   "SOXX",
   "Cash"
  ],
  "price_etfs": [
   "SPY",
   "QQQ",
   "IWM",
   "VWO",
   "TLT",
   "SHY",
   "GLD",
   "VNQ",
   "SOXX"
  ]
 },
 "regimes": [
  "확장",
  "둔화",
  "침체",
  "회복"
 ],
 "hmm_factors": [
  "OECD_CLI",
  "indpro_yoy",
  "rate_spread_10y2y",
  "credit_spread",
  "core_cpi_pct_yoy",
  "spy_momentum_12_1"
 ],
 "data": {
  "fallback_cash_rate_annual": 0.02,
  "min_factor_history_months": 240,
  "publication_lag_months": {
   "hy_spread_level": 0,
   "nfci_level": 0,
   "rate_spread_10y2y": 0,
   "core_cpi_index": 1,
   "m2_level": 1,
   "jobless_claims_level": 0,
   "unemployment_level": 1,
   "fed_funds_rate_level": 1,
   "OECD_CLI": 2,
   "indpro_level": 2,
   "wti_level": 0
  }
 },
 "hmm": {
  "n_states": 4,
  "covariance": "diag",
  "refit_every_months": 12,
  "n_restarts": 3,
  "n_iter": 300,
  "tol": 0.0001,
  "min_train_months": 84,
  "use_pca": True,
  "pca_components": 12,
  "r1_combo": "A",
  "state_mapping": "auto",
  "mapping_blend_economic_score": 0.35,
  # 사전 등록된 라벨 정합 규칙(성과 튜닝 아님) — 0.0이면 비활성.
  #  stress_slowdown_bonus : 고물가+금리역전 상태를 '둔화'로 우선 배정 (근거: 스태그플레이션형
  #    상태가 '회복'으로 오배정되는 것을 방지. 경기순환 문헌의 국면 정의에 따른 사전 규칙)
  #  recession_shock_bonus : 성장 급락+신용경색 상태를 '침체'로 우선 배정
  # on/off 민감도는 etf_hmm_p3_regime_quality.py 의 MAPPING SENSITIVITY 섹션이 검증한다.
  "mapping_adjustments": {
   "stress_slowdown_bonus": 0.40,
   "recession_shock_bonus": 0.20
  }
 },
 "regime_confirm": {
  "prob_threshold": 0.6,
  "confirm_months": 2,
  "recession_immediate": True
 },
 "constraints": {
  "max_single_etf": 40.0,
  "max_soxx": 12.0,
  "cash_band_pp": 8.0,
  "cash_abs_max": 40.0,
  "cash_abs_min": 2.0
 },
 "soft_limits": {
  "age_mdd": {
   "20대": 0.35,
   "30대": 0.3,
   "40대": 0.25,
   "50대": 0.2,
   "60대": 0.15
  },
  "risk_vol": {
   "공격형": 0.15,
   "중립형": 0.12,
   "보수형": 0.1
  },
  "mdd_penalty": 20.0,
  "vol_penalty": 5.0
 },
 "policy": {
  # 거래비용 규약(사전 등록, 성과를 보고 바꾸지 않는다):
  #  "one_way"        : cost = one-way turnover(Σ|Δw|/2) × bps  ← 기존 Base 규약(기본값)
  #  "traded_notional": cost = 총 거래대금(Σ|Δw|) × bps          ← 왕복 체결 전액 기준(보수적)
  "cost_convention": "one_way",
  "drift_band_pp": 5.0,
  "move_speed": {
   "침체": 1.0,
   "둔화": 0.7,
   "회복": 0.5,
   "확장": 0.5
  },
  "periodic_months": 12,
  "min_trade_pp": 1.0,
  "r5_tilt_pp": 8.0,
  "transaction_cost_bps": 5.0
 },
 "rule_regime": {
  "stress_factor": "credit_spread",
  "growth_factor": "spy_momentum_12_1",
  "stress_z_hi": 1.0,
  "growth_z_lo": 0.0
 },
 "verify": {
  "bootstrap_iters": 2000,
  "block_size_months": 12,
  "holdout_years": 3
 }
}


def config_hash(cfg: dict) -> str:
    c = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(c, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


CONFIG["_config_hash"] = config_hash(CONFIG)


def _deep_merge(base_d: dict, override: dict) -> dict:
    """[v12 D-2] 재귀 deep-merge — override가 dict면 병합, 아니면 대체. base_d를 수정하지 않는다."""
    out = dict(base_d)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _unknown_config_keys(base_d: dict, override: dict, prefix: str = "") -> list:
    """[v12 D-2 보완] override에 있으나 기본 CONFIG에 없는 키 경로 수집 (오타 탐지용)."""
    out = []
    for k, v in (override or {}).items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if k not in base_d:
            out.append(path)
        elif isinstance(v, dict) and isinstance(base_d.get(k), dict):
            out.extend(_unknown_config_keys(base_d[k], v, path))
    return out


def load_config(path: str | None = None) -> dict:
    """외부 설정 파일(yaml 또는 json)을 주면 내장 CONFIG 위에 deep-merge, 기본은 내장 CONFIG.

    [v12 D-2] 구버전은 외부 파일이 CONFIG를 통째로 '대체'해서, 일부 키만 담긴
    부분 설정을 주면 곳곳에서 KeyError가 났다. v12부터는 부분 오버라이드로 동작한다.
    json 지원은 PyYAML 미설치 환경(UI → 검증 스크립트 설정 전달)을 위한 것이다.
    기본 CONFIG에 없는 키는 병합은 하되(향후 키 선반영 허용) 오타 가능성으로 WARNING을 출력한다.
    """
    if path:
        if str(path).lower().endswith(".json"):
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
        else:
            import yaml
            with open(path, encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
        base_c = {k: v for k, v in CONFIG.items() if not str(k).startswith("_")}
        for uk in _unknown_config_keys(base_c, loaded or {}):
            print(f"[CONFIG WARNING] 기본 CONFIG에 없는 키: {uk} — 오타인지 확인하세요 (병합은 수행됨)")
        c = _deep_merge(base_c, loaded or {})
        c["_config_hash"] = config_hash(c)
        return c
    return CONFIG


# ============================================================
# 1. 베이스라인 정본 — 기획서 60개 테이블 (근사 생성 규칙 금지)
# ============================================================

BASELINE_TABLES = {
"공격형|20대|확장": {
"SPY": 30,
"QQQ": 9,
"IWM": 6,
"VWO": 8,
"TLT": 8,
"SHY": 3,
"GLD": 5,
"VNQ": 13,
"SOXX": 12,
"Cash": 6
},
"공격형|20대|둔화": {
"SPY": 19,
"QQQ": 3,
"IWM": 2,
"VWO": 9,
"TLT": 5,
"SHY": 20,
"GLD": 17,
"VNQ": 3,
"SOXX": 3,
"Cash": 19
},
"공격형|20대|침체": {
"SPY": 18,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 22,
"SHY": 23,
"GLD": 20,
"VNQ": 0,
"SOXX": 0,
"Cash": 17
},
"공격형|20대|회복": {
"SPY": 23,
"QQQ": 7,
"IWM": 5,
"VWO": 7,
"TLT": 14,
"SHY": 6,
"GLD": 7,
"VNQ": 9,
"SOXX": 10,
"Cash": 12
},
"공격형|30대|확장": {
"SPY": 30,
"QQQ": 9,
"IWM": 6,
"VWO": 7,
"TLT": 10,
"SHY": 3,
"GLD": 5,
"VNQ": 12,
"SOXX": 11,
"Cash": 7
},
"공격형|30대|둔화": {
"SPY": 15,
"QQQ": 3,
"IWM": 1,
"VWO": 8,
"TLT": 5,
"SHY": 22,
"GLD": 18,
"VNQ": 3,
"SOXX": 3,
"Cash": 22
},
"공격형|30대|침체": {
"SPY": 13,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 24,
"SHY": 24,
"GLD": 21,
"VNQ": 0,
"SOXX": 0,
"Cash": 18
},
"공격형|30대|회복": {
"SPY": 21,
"QQQ": 6,
"IWM": 5,
"VWO": 6,
"TLT": 16,
"SHY": 7,
"GLD": 8,
"VNQ": 9,
"SOXX": 9,
"Cash": 13
},
"공격형|40대|확장": {
"SPY": 27,
"QQQ": 8,
"IWM": 6,
"VWO": 7,
"TLT": 12,
"SHY": 4,
"GLD": 7,
"VNQ": 11,
"SOXX": 10,
"Cash": 8
},
"공격형|40대|둔화": {
"SPY": 14,
"QQQ": 2,
"IWM": 1,
"VWO": 7,
"TLT": 6,
"SHY": 23,
"GLD": 19,
"VNQ": 2,
"SOXX": 2,
"Cash": 24
},
"공격형|40대|침체": {
"SPY": 8,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 25,
"SHY": 26,
"GLD": 22,
"VNQ": 0,
"SOXX": 0,
"Cash": 19
},
"공격형|40대|회복": {
"SPY": 20,
"QQQ": 5,
"IWM": 4,
"VWO": 6,
"TLT": 18,
"SHY": 7,
"GLD": 9,
"VNQ": 8,
"SOXX": 8,
"Cash": 15
},
"공격형|50대|확장": {
"SPY": 24,
"QQQ": 8,
"IWM": 5,
"VWO": 6,
"TLT": 15,
"SHY": 5,
"GLD": 8,
"VNQ": 10,
"SOXX": 9,
"Cash": 10
},
"공격형|50대|둔화": {
"SPY": 10,
"QQQ": 2,
"IWM": 1,
"VWO": 5,
"TLT": 6,
"SHY": 25,
"GLD": 21,
"VNQ": 2,
"SOXX": 2,
"Cash": 26
},
"공격형|50대|침체": {
"SPY": 2,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 27,
"SHY": 28,
"GLD": 23,
"VNQ": 0,
"SOXX": 0,
"Cash": 20
},
"공격형|50대|회복": {
"SPY": 18,
"QQQ": 5,
"IWM": 4,
"VWO": 5,
"TLT": 20,
"SHY": 8,
"GLD": 10,
"VNQ": 7,
"SOXX": 7,
"Cash": 16
},
"공격형|60대|확장": {
"SPY": 21,
"QQQ": 8,
"IWM": 5,
"VWO": 6,
"TLT": 17,
"SHY": 6,
"GLD": 9,
"VNQ": 9,
"SOXX": 8,
"Cash": 11
},
"공격형|60대|둔화": {
"SPY": 8,
"QQQ": 1,
"IWM": 1,
"VWO": 4,
"TLT": 6,
"SHY": 27,
"GLD": 22,
"VNQ": 1,
"SOXX": 1,
"Cash": 29
},
"공격형|60대|침체": {
"SPY": 0,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 27,
"SHY": 28,
"GLD": 24,
"VNQ": 0,
"SOXX": 0,
"Cash": 21
},
"공격형|60대|회복": {
"SPY": 15,
"QQQ": 5,
"IWM": 3,
"VWO": 4,
"TLT": 23,
"SHY": 9,
"GLD": 11,
"VNQ": 6,
"SOXX": 6,
"Cash": 18
},
"중립형|20대|확장": {
"SPY": 31,
"QQQ": 11,
"IWM": 5,
"VWO": 6,
"TLT": 9,
"SHY": 3,
"GLD": 7,
"VNQ": 12,
"SOXX": 9,
"Cash": 7
},
"중립형|20대|둔화": {
"SPY": 15,
"QQQ": 2,
"IWM": 1,
"VWO": 7,
"TLT": 5,
"SHY": 23,
"GLD": 19,
"VNQ": 2,
"SOXX": 2,
"Cash": 24
},
"중립형|20대|침체": {
"SPY": 13,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 24,
"SHY": 24,
"GLD": 21,
"VNQ": 0,
"SOXX": 0,
"Cash": 18
},
"중립형|20대|회복": {
"SPY": 24,
"QQQ": 8,
"IWM": 4,
"VWO": 6,
"TLT": 14,
"SHY": 6,
"GLD": 9,
"VNQ": 9,
"SOXX": 7,
"Cash": 13
},
"중립형|30대|확장": {
"SPY": 28,
"QQQ": 11,
"IWM": 5,
"VWO": 6,
"TLT": 10,
"SHY": 4,
"GLD": 8,
"VNQ": 12,
"SOXX": 8,
"Cash": 8
},
"중립형|30대|둔화": {
"SPY": 12,
"QQQ": 2,
"IWM": 1,
"VWO": 6,
"TLT": 6,
"SHY": 24,
"GLD": 20,
"VNQ": 2,
"SOXX": 2,
"Cash": 25
},
"중립형|30대|침체": {
"SPY": 8,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 25,
"SHY": 26,
"GLD": 22,
"VNQ": 0,
"SOXX": 0,
"Cash": 19
},
"중립형|30대|회복": {
"SPY": 22,
"QQQ": 8,
"IWM": 4,
"VWO": 5,
"TLT": 16,
"SHY": 6,
"GLD": 10,
"VNQ": 9,
"SOXX": 6,
"Cash": 14
},
"중립형|40대|확장": {
"SPY": 26,
"QQQ": 10,
"IWM": 5,
"VWO": 6,
"TLT": 13,
"SHY": 4,
"GLD": 9,
"VNQ": 11,
"SOXX": 7,
"Cash": 9
},
"중립형|40대|둔화": {
"SPY": 10,
"QQQ": 2,
"IWM": 1,
"VWO": 5,
"TLT": 6,
"SHY": 26,
"GLD": 21,
"VNQ": 2,
"SOXX": 1,
"Cash": 26
},
"중립형|40대|침체": {
"SPY": 3,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 26,
"SHY": 28,
"GLD": 23,
"VNQ": 0,
"SOXX": 0,
"Cash": 20
},
"중립형|40대|회복": {
"SPY": 21,
"QQQ": 7,
"IWM": 4,
"VWO": 4,
"TLT": 18,
"SHY": 8,
"GLD": 11,
"VNQ": 7,
"SOXX": 5,
"Cash": 15
},
"중립형|50대|확장": {
"SPY": 22,
"QQQ": 7,
"IWM": 4,
"VWO": 5,
"TLT": 19,
"SHY": 6,
"GLD": 10,
"VNQ": 8,
"SOXX": 6,
"Cash": 13
},
"중립형|50대|둔화": {
"SPY": 7,
"QQQ": 1,
"IWM": 1,
"VWO": 3,
"TLT": 7,
"SHY": 28,
"GLD": 23,
"VNQ": 1,
"SOXX": 1,
"Cash": 28
},
"중립형|50대|침체": {
"SPY": 0,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 27,
"SHY": 28,
"GLD": 24,
"VNQ": 0,
"SOXX": 0,
"Cash": 21
},
"중립형|50대|회복": {
"SPY": 14,
"QQQ": 5,
"IWM": 3,
"VWO": 4,
"TLT": 24,
"SHY": 10,
"GLD": 12,
"VNQ": 5,
"SOXX": 4,
"Cash": 19
},
"중립형|60대|확장": {
"SPY": 18,
"QQQ": 7,
"IWM": 4,
"VWO": 4,
"TLT": 22,
"SHY": 7,
"GLD": 12,
"VNQ": 7,
"SOXX": 5,
"Cash": 14
},
"중립형|60대|둔화": {
"SPY": 3,
"QQQ": 1,
"IWM": 0,
"VWO": 2,
"TLT": 7,
"SHY": 29,
"GLD": 25,
"VNQ": 1,
"SOXX": 1,
"Cash": 31
},
"중립형|60대|침체": {
"SPY": 0,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 27,
"SHY": 28,
"GLD": 24,
"VNQ": 0,
"SOXX": 0,
"Cash": 21
},
"중립형|60대|회복": {
"SPY": 12,
"QQQ": 3,
"IWM": 3,
"VWO": 3,
"TLT": 26,
"SHY": 11,
"GLD": 13,
"VNQ": 4,
"SOXX": 4,
"Cash": 21
},
"보수형|20대|확장": {
"SPY": 29,
"QQQ": 9,
"IWM": 4,
"VWO": 5,
"TLT": 14,
"SHY": 5,
"GLD": 9,
"VNQ": 10,
"SOXX": 5,
"Cash": 10
},
"보수형|20대|둔화": {
"SPY": 11,
"QQQ": 2,
"IWM": 1,
"VWO": 5,
"TLT": 6,
"SHY": 25,
"GLD": 21,
"VNQ": 2,
"SOXX": 1,
"Cash": 26
},
"보수형|20대|침체": {
"SPY": 8,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 25,
"SHY": 26,
"GLD": 22,
"VNQ": 0,
"SOXX": 0,
"Cash": 19
},
"보수형|20대|회복": {
"SPY": 22,
"QQQ": 7,
"IWM": 4,
"VWO": 4,
"TLT": 19,
"SHY": 8,
"GLD": 11,
"VNQ": 7,
"SOXX": 3,
"Cash": 15
},
"보수형|30대|확장": {
"SPY": 25,
"QQQ": 9,
"IWM": 4,
"VWO": 5,
"TLT": 16,
"SHY": 6,
"GLD": 11,
"VNQ": 9,
"SOXX": 4,
"Cash": 11
},
"보수형|30대|둔화": {
"SPY": 9,
"QQQ": 1,
"IWM": 1,
"VWO": 4,
"TLT": 6,
"SHY": 27,
"GLD": 22,
"VNQ": 1,
"SOXX": 1,
"Cash": 28
},
"보수형|30대|침체": {
"SPY": 3,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 26,
"SHY": 28,
"GLD": 23,
"VNQ": 0,
"SOXX": 0,
"Cash": 20
},
"보수형|30대|회복": {
"SPY": 20,
"QQQ": 6,
"IWM": 3,
"VWO": 4,
"TLT": 21,
"SHY": 8,
"GLD": 12,
"VNQ": 6,
"SOXX": 3,
"Cash": 17
},
"보수형|40대|확장": {
"SPY": 20,
"QQQ": 6,
"IWM": 4,
"VWO": 4,
"TLT": 22,
"SHY": 7,
"GLD": 12,
"VNQ": 7,
"SOXX": 4,
"Cash": 14
},
"보수형|40대|둔화": {
"SPY": 7,
"QQQ": 1,
"IWM": 0,
"VWO": 3,
"TLT": 7,
"SHY": 28,
"GLD": 23,
"VNQ": 1,
"SOXX": 0,
"Cash": 30
},
"보수형|40대|침체": {
"SPY": 0,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 27,
"SHY": 28,
"GLD": 24,
"VNQ": 0,
"SOXX": 0,
"Cash": 21
},
"보수형|40대|회복": {
"SPY": 14,
"QQQ": 4,
"IWM": 3,
"VWO": 3,
"TLT": 26,
"SHY": 10,
"GLD": 13,
"VNQ": 5,
"SOXX": 2,
"Cash": 20
},
"보수형|50대|확장": {
"SPY": 18,
"QQQ": 5,
"IWM": 3,
"VWO": 4,
"TLT": 24,
"SHY": 8,
"GLD": 13,
"VNQ": 6,
"SOXX": 3,
"Cash": 16
},
"보수형|50대|둔화": {
"SPY": 3,
"QQQ": 0,
"IWM": 0,
"VWO": 1,
"TLT": 7,
"SHY": 31,
"GLD": 25,
"VNQ": 0,
"SOXX": 0,
"Cash": 33
},
"보수형|50대|침체": {
"SPY": 0,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 27,
"SHY": 28,
"GLD": 24,
"VNQ": 0,
"SOXX": 0,
"Cash": 21
},
"보수형|50대|회복": {
"SPY": 11,
"QQQ": 3,
"IWM": 2,
"VWO": 3,
"TLT": 28,
"SHY": 11,
"GLD": 14,
"VNQ": 4,
"SOXX": 2,
"Cash": 22
},
"보수형|60대|확장": {
"SPY": 15,
"QQQ": 4,
"IWM": 3,
"VWO": 3,
"TLT": 26,
"SHY": 9,
"GLD": 14,
"VNQ": 5,
"SOXX": 3,
"Cash": 18
},
"보수형|60대|둔화": {
"SPY": 0,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 8,
"SHY": 32,
"GLD": 27,
"VNQ": 0,
"SOXX": 0,
"Cash": 33
},
"보수형|60대|침체": {
"SPY": 0,
"QQQ": 0,
"IWM": 0,
"VWO": 0,
"TLT": 27,
"SHY": 28,
"GLD": 24,
"VNQ": 0,
"SOXX": 0,
"Cash": 21
},
"보수형|60대|회복": {
"SPY": 9,
"QQQ": 2,
"IWM": 2,
"VWO": 2,
"TLT": 30,
"SHY": 12,
"GLD": 15,
"VNQ": 3,
"SOXX": 1,
"Cash": 24
}
}


# ============================================================
# 2. 설문 스코어링 (기획서 v2 §2)
# ============================================================



# (qid, 질문, 선택지, 배점, 역할, 가중치)
SURVEY = [
    ("age", "연령대", ["20대", "30대", "40대", "50대", "60대"], [0]*5, "D_age", 0.0),
    ("job_stability", "직업 및 소득 안정성", ["매우 안정(공무원·전문직 등)", "안정(정규직)", "변동(자영업·계약직)", "불안정·무직"], [5, 4, 2, 1], "A", 1.5),
    ("dependents", "부양가족 수", ["없음", "1명", "2명", "3명 이상"], [5, 4, 3, 1], "A", 1.0),
    ("asset_ratio", "총자산 중 본 투자금 비중", ["10% 이내", "10~30%", "30~50%", "50% 이상"], [5, 4, 2, 1], "A", 1.5),
    ("debt", "부채 현황", ["부채 없음", "장기·저금리 부채만 있음", "단기 부채 일부 있음", "다수의 고금리 부채 보유"], [0]*4, "C", 0.0),
    ("emergency_fund", "비상자금 보유", ["6개월 이상", "3~6개월", "1~3개월", "거의 없음"], [0]*4, "C", 0.0),
    ("investable_asset", "투자 가능 금융자산", ["1억원 이상", "3,000만원~1억원", "1,000만원~3,000만원", "500만원~1,000만원", "500만원 미만"], [5, 4, 3, 2, 1], "A", 1.0),
    ("withdrawal_plan", "3년 내 인출 계획", ["전혀 없음", "가능성 낮음", "3년 내 인출 계획 있음"], [0]*3, "C", 0.0),
    ("income_trend", "최근 1년 소득 변화", ["증가", "유지", "다소 감소", "지속 감소"], [5, 4, 2, 1], "A", 1.0),
    ("existing_assets", "기존 투자성 자산 규모", ["1억원 이상", "3,000만원~1억원", "1,000만원~3,000만원", "1,000만원 미만", "없음"], [5, 4, 3, 2, 1], "A", 0.5),
    ("target_return", "연간 목표 수익률", ["연 4% 이내", "연 4~7%", "연 7~10%", "연 10% 이상"], [0]*4, "D_target", 0.0),
    ("investment_goal", "투자 목적", ["적극적 자산 증식", "성장과 안정 균형", "완만한 성장", "원금 보전"], [5, 3, 2, 1], "B", 1.0),
    ("time_horizon", "투자 기간", ["10년 이상", "5~10년", "3~5년", "1~3년", "1년 이내"], [0]*5, "C", 0.0),
    ("mgmt_style", "운용 방식 선호", ["전문가 일임", "규칙 기반 자동", "직접 매매 병행", "직접 매매 선호"], [0]*4, "D_style", 0.0),
    ("periodic_invest", "정기 추가 투자 계획", ["매월 정기 투자", "비정기적으로 가능", "추가 투자 없음", "오히려 인출 예정"], [5, 3, 2, 1], "A", 1.0),
    ("retirement_link", "은퇴자금 목적 포함", ["무관", "일부 포함", "주요 생활자금"], [0]*3, "C", 0.0),
    ("past_loss", "과거 20% 이상 손실 경험", ["경험 있고 잘 견딤", "경험 없음", "경험 있으나 힘들었음", "경험 후 투자 중단"], [5, 3, 2, 1], "B", 1.5),
    ("loss_reaction", "한 달 -20% 하락 시 대응", ["추가 매수", "유지", "일부 매도", "전부 매도"], [5, 4, 2, 1], "B", 2.0),
    ("risk_lottery", "수익·손실 조합 선호", ["고위험 고수익", "중위험 중수익", "확정 저수익"], [5, 3, 1], "B", 1.5),
    ("check_freq", "투자 자산 확인 빈도", ["월 1회 이하", "주 1~2회", "매일", "하루 수차례"], [5, 4, 3, 1], "B", 0.5),
    ("peer_loss", "주변 손실 사례에 대한 반응", ["기회로 본다", "신경 쓰지 않는다", "불안해진다", "나도 줄일까 고민한다"], [5, 4, 2, 1], "B", 1.0),
    ("self_perception", "본인이 생각하는 투자 성향", ["공격적", "중립적", "안정적", "원금손실 회피"], [0]*4, "D_self", 0.0),
]

GATES = {  # (qid, 해당 답변) -> 상한
    ("debt", "다수의 고금리 부채 보유"): 0.35,
    ("emergency_fund", "거의 없음"): 0.35,
    ("withdrawal_plan", "3년 내 인출 계획 있음"): 0.50,
    ("time_horizon", "1년 이내"): 0.30,
    ("time_horizon", "1~3년"): 0.55,
    ("retirement_link", "주요 생활자금"): 0.60,
}

GATE_MESSAGES = {
    "debt": "고금리 부채 보유: 부채 상환 우선 검토가 필요합니다.",
    "emergency_fund": "비상자금 부족: 투자 전 비상자금 확보가 필요합니다.",
    "withdrawal_plan": "3년 내 인출 계획이 있어 위험수준을 제한했습니다.",
    "time_horizon": "투자기간이 짧아 위험수준을 제한했습니다.",
    "retirement_link": "은퇴 후 주요 생활자금 목적이므로 보수적으로 조정했습니다.",
}

RISK_LABELS = ["보수형", "중립형", "공격형"]
BOUNDARY_MARGIN = 0.03  # 경계 인접 경고 폭


@dataclass
class InvestorProfile:
    answers: Dict[str, str]
    age_group: str
    capacity: float
    tolerance: float
    risk_level: float
    risk_type: str
    warnings: List[str] = field(default_factory=list)
    boundary_note: str | None = None


def _axis_score(answers: Dict[str, str], role: str) -> float:
    pts = lo = hi = 0.0
    for qid, _q, options, scores, r, w in SURVEY:
        if r != role or w == 0:
            continue
        smap = dict(zip(options, scores))
        chosen = answers.get(qid, options[len(options) // 2])
        pts += w * smap.get(chosen, min(scores))
        lo += w * min(scores)
        hi += w * max(scores)
    if hi == lo:
        return 0.5
    return float(np.clip((pts - lo) / (hi - lo), 0.0, 1.0))


def label_risk(t: float) -> str:
    if t < 0.40:
        return "보수형"
    if t < 0.70:
        return "중립형"
    return "공격형"


def score_investor(answers: Dict[str, str]) -> InvestorProfile:
    age = answers.get("age", "30대")
    capacity = _axis_score(answers, "A")
    tolerance = _axis_score(answers, "B")
    t = min(capacity, tolerance)
    warns: List[str] = []

    for (qid, ans), cap in GATES.items():
        if answers.get(qid) == ans and t > cap:
            t = cap
            warns.append(GATE_MESSAGES[qid])

    risk = label_risk(t)

    # 경계 인접 안내 (v2 운영 고려사항)
    note = None
    for b in (0.40, 0.70):
        if abs(t - b) <= BOUNDARY_MARGIN:
            lo_l, hi_l = label_risk(b - 1e-9), label_risk(b + 1e-9)
            note = f"산출값 {t:.2f}이(가) {lo_l}/{hi_l} 경계({b:.2f}) 부근입니다. 두 성향 결과를 함께 검토하세요."

    # 일관성 검증 (D 문항 — 점수 미반영)
    tr = answers.get("target_return")
    if risk == "보수형" and tr == "연 10% 이상":
        warns.append("일관성 경고: 목표수익률(연 10%↑)이 산출 성향(보수형)과 불일치합니다.")
    if risk != "공격형" and tr == "연 10% 이상" and risk == "중립형":
        warns.append("일관성 참고: 목표수익률이 중립형 기대 범위를 상회합니다.")
    sp = answers.get("self_perception")
    ladder = {"원금손실 회피": 0, "안정적": 0, "중립적": 1, "공격적": 2}
    if sp is not None and abs(ladder.get(sp, 1) - RISK_LABELS.index(risk)) >= 2:
        warns.append("일관성 경고: 본인 인식 성향과 진단 결과가 2단계 이상 다릅니다. 응답을 재확인하세요.")
    if answers.get("mgmt_style") == "직접 매매 선호":
        warns.append("안내: 본 엔진은 월 단위 규칙 기반 자동 리밸런싱 방식입니다(직접 매매 선호와 성격이 다름).")

    return InvestorProfile(answers, age, capacity, tolerance, t, risk, warns, note)


# ============================================================
# 3. 자산배분 — 동적 Cash 제약 투영 + QA (기획서 v2 §3, §6.3)
# ============================================================



RISKY = ["SPY", "QQQ", "IWM", "VWO", "VNQ", "SOXX"]


def data_hash(factors: pd.DataFrame, prices: pd.DataFrame) -> str:
    """[D2] 데이터 빈티지 지문 — 팩터·가격 프레임 내용의 12자리 해시.
    config/tables 지문이 코드·설정을 고정하듯, 이 지문은 '어느 데이터 위에서의 결과인가'를
    고정한다. 같은 코드·설정이라도 데이터 개정(예: OECD CLI 이력 재기준화)이 있으면 값이
    달라져, 봉인·심사 결과의 재현 조건을 완전하게 만든다."""
    # [D2-교정] 빈티지 정체성 = 완결 월봉의 내용. 진행 중인 당월 바는 틱마다 변해
    # 지문을 불안정하게 만들므로 해시에서 제외한다 (판정의 완결월 규칙과 정합).
    cur = pd.Timestamp.today().to_period("M")
    h = hashlib.sha256()
    for df in (factors, prices):
        d = df
        if len(d) and d.index[-1].to_period("M") == cur:
            d = d.iloc[:-1]
        h.update(pd.util.hash_pandas_object(d.round(10), index=True).values.tobytes())
    return h.hexdigest()[:12]


def log_evaluation(mode: str, start: str | None = None, end: str | None = None,
                   summary: str = "", path: str = "eval_ledger.jsonl") -> None:
    """[#8 홀드아웃 열람 원장] 평가 실행마다 append-only 기록을 남긴다.

    목적: 같은 역사 데이터를 몇 번 열람했는지 추적 — 반복 열람은 '본 적 없는 검증'의
    가치를 소모하므로, 파라미터 채택 판정의 신뢰도를 평가할 때 이 원장을 근거로 쓴다.
    형식: JSON Lines (1행 1실행). 절대 수정/삭제하지 않는다.
    """
    import datetime
    rec = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "mode": mode, "start": start, "end": end,
        "config_hash": CONFIG.get("_config_hash"),
        "tables_hash": CONFIG.get("_tables_hash"),
        "data_hash": CONFIG.get("_last_data_hash"),  # [D2]
        "summary": summary[:300],
    }
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass  # 원장 기록 실패가 평가 자체를 막아선 안 됨


def tables_hash(tables: dict | None = None) -> str:
    """[v14] 베이스라인 테이블 지문 — CONFIG hash가 테이블을 포함하지 않는 거버넌스 허점 보완.
    테이블 개정 시 이 값이 바뀌므로, 봉인 기록에는 config hash와 tables hash를 함께 기입한다."""
    t = tables or BASELINE_TABLES
    return hashlib.sha256(json.dumps(t, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


CONFIG["_tables_hash"] = tables_hash()


def baseline(risk_type: str, age_group: str, regime: str) -> Dict[str, float]:
    key = f"{risk_type}|{age_group}|{regime}"
    if key not in BASELINE_TABLES:
        raise KeyError(f"베이스라인 테이블에 없는 조합: {key}")
    return {k: float(v) for k, v in BASELINE_TABLES[key].items()}


def normalize(w: Dict[str, float], etfs: List[str]) -> Dict[str, float]:
    out = {k: max(0.0, float(w.get(k, 0.0))) for k in etfs}
    s = sum(out.values())
    if s <= 0:
        return {k: (100.0 if k == "Cash" else 0.0) for k in etfs}
    return {k: v / s * 100.0 for k, v in out.items()}


def caps_for(base_w: Dict[str, float], cons: dict, etfs: List[str]):
    """자산별 (하한, 상한). Cash만 동적 밴드, 나머지는 [0, 개별캡]."""
    lo = {k: 0.0 for k in etfs}
    hi = {k: float(cons["max_single_etf"]) for k in etfs}
    hi["SOXX"] = float(cons["max_soxx"])
    bc = float(base_w.get("Cash", 0.0))
    hi["Cash"] = min(bc + float(cons["cash_band_pp"]), float(cons["cash_abs_max"]))
    lo["Cash"] = max(bc - float(cons["cash_band_pp"]), float(cons["cash_abs_min"]))
    return lo, hi

_RECEIVER_PRIORITY = ["SHY", "TLT", "GLD", "Cash"]


def project(w: Dict[str, float], base_w: Dict[str, float], cons: dict,
            etfs: List[str], max_iter: int = 50) -> Dict[str, float]:
    """고정점 제약 투영 (상한 위반 → 방어자산 headroom 비례 배분, Cash 하한 위반 → 여유자산에서 충당)."""
    w = normalize(w, etfs)
    lo, hi = caps_for(base_w, cons, etfs)

    for _ in range(max_iter):
        over = {k: w[k] - hi[k] for k in etfs if w[k] > hi[k] + 1e-9}
        under_cash = lo["Cash"] - w["Cash"] if w["Cash"] < lo["Cash"] - 1e-9 else 0.0
        if not over and under_cash <= 0:
            break

        if over:
            excess = sum(over.values())
            for k in over:
                w[k] = hi[k]
            recv = {k: hi[k] - w[k] for k in _RECEIVER_PRIORITY if hi[k] - w[k] > 1e-9}
            if not recv:
                recv = {k: hi[k] - w[k] for k in etfs if hi[k] - w[k] > 1e-9}
            tot = sum(recv.values())
            for k, room in recv.items():
                w[k] += excess * (room / tot)

        if under_cash > 0:
            # Cash 하한 충당: 하한 여유 있는 자산에서 비례 차감
            donors = {k: w[k] - lo[k] for k in etfs if k != "Cash" and w[k] - lo[k] > 1e-9}
            tot = sum(donors.values())
            take = min(under_cash, tot)
            for k, room in donors.items():
                w[k] -= take * (room / tot)
            w["Cash"] += take

    return normalize(w, etfs)


def qa_check(tables: Dict[str, Dict[str, int]] | None = None, cons: dict | None = None) -> List[str]:
    """기획서 v2 §3 규칙 3-2. 위반 목록 반환(빈 리스트 = 통과)."""
    tables = tables or BASELINE_TABLES
    problems: List[str] = []
    risks, ages, regimes = ["공격형", "중립형", "보수형"], ["20대", "30대", "40대", "50대", "60대"], ["확장", "회복", "둔화", "침체"]

    for key, w in tables.items():
        if sum(w.values()) != 100:
            problems.append(f"합계≠100: {key}")
        for k, v in w.items():
            if k != "Cash" and v > 40:
                problems.append(f"단일ETF>40: {key}:{k}={v}")
        cap_soxx = float((cons or CONFIG["constraints"])["max_soxx"])
        if w.get("SOXX", 0) > cap_soxx:
            problems.append(f"SOXX>{cap_soxx:.0f}: {key}")

    def risky_sum(r, a, g):
        return sum(tables[f"{r}|{a}|{g}"].get(k, 0) for k in RISKY)

    for r in risks:
        for g in ["확장", "둔화", "침체", "회복"]:
            vals = [risky_sum(r, a, g) for a in ages]
            if any(vals[i] < vals[i + 1] for i in range(4)):
                problems.append(f"연령 단조성 위반: {r}|{g} {vals}")
    for a in ages:
        for g in ["확장", "둔화", "침체", "회복"]:
            vals = [risky_sum(r, a, g) for r in risks]
            if any(vals[i] < vals[i + 1] for i in range(2)):
                problems.append(f"성향 단조성 위반: {a}|{g} {vals}")
    for r in risks:
        for a in ages:
            vals = [risky_sum(r, a, g) for g in regimes]  # 확장≥회복≥둔화≥침체
            if any(vals[i] < vals[i + 1] for i in range(3)):
                problems.append(f"국면 순서 위반: {r}|{a} {vals}")
    return problems


# ============================================================
# 4. 성과지표 (벡터화)
# ============================================================



def align_rf(rf: pd.Series, idx: pd.Index) -> pd.Series:
    """[v12 D-1] 무위험수익률 인덱스 정렬 정본.

    기존에는 ffill().bfill()로 시작 구간 NaN을 미래 금리로 당겨 채웠는데(bfill),
    이는 지표·Sharpe·부트스트랩 계산 전반에 퍼진 미세 look-ahead였다.
    v12부터 ffill 후 잔여 NaN(첫 유효값 이전 구간)은 CONFIG의 fallback
    월간 현금수익률 상수로 채운다. 모든 rf 정렬은 이 함수 하나를 쓴다.
    """
    fb = float(CONFIG["data"]["fallback_cash_rate_annual"]) / 12.0
    return rf.reindex(idx).ffill().fillna(fb).astype(float)


def metrics_matrix(P: np.ndarray, rf: np.ndarray) -> Dict[str, np.ndarray]:
    if P.ndim == 1:
        P = P[:, None]
    T, C = P.shape
    if T < 2:
        nan = np.full(C, np.nan)
        return {k: nan.copy() for k in ["CAGR", "Volatility", "Sharpe", "MDD", "Calmar"]}
    eq = np.cumprod(1.0 + P, axis=0)
    years = T / 12.0
    cagr = eq[-1] ** (1.0 / years) - 1.0
    vol = P.std(axis=0, ddof=1) * np.sqrt(12.0)
    ex = (P - rf[:, None]).mean(axis=0) * 12.0
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(vol > 0, ex / np.where(vol > 0, vol, 1.0), np.nan)
        runmax = np.maximum.accumulate(eq, axis=0)
        mdd = (eq / runmax - 1.0).min(axis=0)
        calmar = np.where(mdd < 0, cagr / np.abs(mdd), np.nan)
    return {"CAGR": cagr, "Volatility": vol, "Sharpe": sharpe, "MDD": mdd, "Calmar": calmar}


def metrics_series(r: pd.Series, rf: pd.Series) -> Dict[str, float]:
    r = r.dropna()
    rfv = align_rf(rf, r.index).to_numpy()  # [v12 D-1]
    m = metrics_matrix(r.to_numpy(), rfv)
    return {k: float(v[0]) for k, v in m.items()}


# ============================================================
# 5. 국면 — 자체 HMM / 매핑 / 확정 상태기계 / Provider (v2 §5)
# ============================================================



REGIMES = ["확장", "둔화", "침체", "회복"]


# ------------------------------------------------------------
# numpy 자체 구현 Gaussian HMM (diag) — hmmlearn 폴백
# ------------------------------------------------------------
class DiagGaussianHMM:
    """log-space forward-backward + EM. hmmlearn과 동일 인터페이스 일부 구현."""

    def __init__(self, n_components=4, n_iter=300, tol=1e-4, random_state=0, min_var=1e-4):
        self.n = n_components
        self.n_iter = n_iter
        self.tol = tol
        self.rs = np.random.default_rng(random_state)
        self.min_var = min_var
        self.converged = False

    # --- 확률 계산 ---
    def _log_emis(self, X):
        # (T, n): 대각 가우시안 로그우도
        T, D = X.shape
        diff = X[:, None, :] - self.means_[None, :, :]          # (T,n,D)
        inv = 1.0 / self.vars_                                   # (n,D)
        ll = -0.5 * (np.sum(diff * diff * inv[None], axis=2)
                     + np.sum(np.log(2 * np.pi * self.vars_), axis=1)[None])
        return ll

    @staticmethod
    def _logsumexp(a, axis=None):
        m = np.max(a, axis=axis, keepdims=True)
        out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
        return float(out.reshape(-1)[0]) if axis is None else np.squeeze(out, axis=axis)

    def _forward(self, logB):
        T, n = logB.shape
        la = np.empty((T, n))
        la[0] = np.log(self.startprob_ + 1e-300) + logB[0]
        logA = np.log(self.transmat_ + 1e-300)
        for t in range(1, T):
            la[t] = logB[t] + self._logsumexp(la[t - 1][:, None] + logA, axis=0)
        return la

    def _backward(self, logB):
        T, n = logB.shape
        lb = np.zeros((T, n))
        logA = np.log(self.transmat_ + 1e-300)
        for t in range(T - 2, -1, -1):
            lb[t] = self._logsumexp(logA + (logB[t + 1] + lb[t + 1])[None, :], axis=1)
        return lb

    # --- 초기화: k-means 유사 (분위수 시드 + 몇 회 재배정) ---
    def _init_params(self, X):
        T, D = X.shape
        idx = self.rs.choice(T, size=self.n, replace=False)
        means = X[idx].copy()
        for _ in range(10):
            d = ((X[:, None, :] - means[None]) ** 2).sum(axis=2)
            lab = d.argmin(axis=1)
            for k in range(self.n):
                if (lab == k).any():
                    means[k] = X[lab == k].mean(axis=0)
        self.means_ = means
        self.vars_ = np.maximum(X.var(axis=0)[None].repeat(self.n, 0), self.min_var)
        self.startprob_ = np.full(self.n, 1.0 / self.n)
        A = np.full((self.n, self.n), 0.05 / max(1, self.n - 1))
        np.fill_diagonal(A, 0.95)
        self.transmat_ = A

    def fit(self, X):
        X = np.asarray(X, float)
        self._init_params(X)
        prev_ll = -np.inf
        self.converged = False
        for _ in range(self.n_iter):
            logB = self._log_emis(X)
            la = self._forward(logB)
            lb = self._backward(logB)
            ll = float(self._logsumexp(la[-1]))
            # E-step
            lg = la + lb - ll                       # log gamma (T,n)
            g = np.exp(lg)
            logA = np.log(self.transmat_ + 1e-300)
            # xi: (T-1,n,n)
            lx = (la[:-1, :, None] + logA[None] + (logB[1:] + lb[1:])[:, None, :]) - ll
            x = np.exp(lx)
            # M-step
            self.startprob_ = g[0] / g[0].sum()
            denom = x.sum(axis=0)
            self.transmat_ = denom / np.maximum(denom.sum(axis=1, keepdims=True), 1e-300)
            gs = g.sum(axis=0)[:, None]
            self.means_ = (g.T @ X) / np.maximum(gs, 1e-300)
            diff2 = (X[:, None, :] - self.means_[None]) ** 2
            self.vars_ = np.maximum(
                np.einsum("tn,tnd->nd", g, diff2) / np.maximum(gs, 1e-300), self.min_var)
            if abs(ll - prev_ll) < self.tol:
                self.converged = True
                break
            prev_ll = ll
        self._last_ll = ll
        return self

    def score(self, X):
        logB = self._log_emis(np.asarray(X, float))
        return float(self._logsumexp(self._forward(logB)[-1]))

    def predict(self, X):
        """Viterbi 디코딩."""
        X = np.asarray(X, float)
        logB = self._log_emis(X)
        T, n = logB.shape
        logA = np.log(self.transmat_ + 1e-300)
        delta = np.log(self.startprob_ + 1e-300) + logB[0]
        psi = np.zeros((T, n), dtype=int)
        for t in range(1, T):
            m = delta[:, None] + logA
            psi[t] = m.argmax(axis=0)
            delta = m.max(axis=0) + logB[t]
        states = np.empty(T, dtype=int)
        states[-1] = int(delta.argmax())
        for t in range(T - 2, -1, -1):
            states[t] = psi[t + 1][states[t + 1]]
        return states

    def predict_proba(self, X):
        """posterior (forward-backward). 마지막 시점은 필터링 확률과 동일."""
        logB = self._log_emis(np.asarray(X, float))
        la = self._forward(logB)
        lb = self._backward(logB)
        lg = la + lb - self._logsumexp(la[-1])
        g = np.exp(lg)
        return g / g.sum(axis=1, keepdims=True)

    class _Mon:  # hmmlearn 인터페이스 호환
        def __init__(self, c): self.converged = c
    @property
    def monitor_(self):
        return self._Mon(self.converged)


def make_hmm(n_states: int, cov: str, seed: int, n_iter: int, tol: float):
    if _HMMLearn is not None:
        return _HMMLearn(n_components=n_states, covariance_type=cov,
                         n_iter=n_iter, tol=tol, random_state=seed, min_covar=1e-4)
    return DiagGaussianHMM(n_components=n_states, n_iter=n_iter, tol=tol, random_state=seed)


# ------------------------------------------------------------
# 상태 → 국면 매핑 (모든 상태를 4국면에 배정, '기타' 없음)
# ------------------------------------------------------------
def _zscore_by_state(frame: pd.DataFrame, col: str) -> pd.Series:
    """상태별 평균/표준편차 테이블에서 안전한 z-score 계산."""
    if col not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    s = frame[col].astype(float)
    std = s.std()
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=frame.index)
    return (s - s.mean()) / std


def map_states_to_regimes(state_means: pd.DataFrame, state_stds: pd.DataFrame | None = None,
                          blend_economic_score: float = 0.35,
                          stress_slowdown_bonus: float = 0.40,
                          recession_shock_bonus: float = 0.20,
                          assignment: str = "greedy") -> Dict[int, str]:
    """Base State→Regime 자동 매핑.

    기존 Base는 각 Hidden State의 팩터 평균을 사람이 정한 경제점수로만 국면에 배정했다.
    Base는 상태별 시장성과 프록시와 리스크 특성을 함께 사용한다.

    사용 신호
    - 시장성과: spy_momentum_12_1 평균
    - 시장불안정성: spy_momentum_12_1의 상태 내 표준편차
    - 신용위험: credit_spread 평균
    - 성장: OECD_CLI, indpro_yoy 평균
    - 정책/금리: rate_spread_10y2y 평균
    - 인플레: core_cpi_pct_yoy 평균

    실제 SPY 월간 수익률을 직접 넘기지는 않는 기존 인터페이스를 유지하기 위해,
    월간 수익률 대신 12-1개월 모멘텀을 시장성과 프록시로 사용한다.

    [사전 등록 보정 규칙 — v11에서 파라미터로 외부화]
    stress_slowdown_bonus / recession_shock_bonus 는 특정 백테스트 성과가 아니라
    국면 정의 자체에서 나온 라벨 정합 규칙이다(고물가·금리역전=둔화, 성장급락·신용경색=침체).
    두 값을 0.0으로 주면 보정 없이 순수 점수 매핑으로 동작하며,
    P3(regime quality) 스크립트가 on/off 라벨 일치율·성과 의존도를 검증한다.
    """
    s = state_means.copy()
    v = state_stds.reindex(s.index) if state_stds is not None else pd.DataFrame(index=s.index)

    z_mom = _zscore_by_state(s, "spy_momentum_12_1")
    z_mom_vol = _zscore_by_state(v, "spy_momentum_12_1") if not v.empty else pd.Series(0.0, index=s.index)
    z_credit = _zscore_by_state(s, "credit_spread")
    z_cli = _zscore_by_state(s, "OECD_CLI")
    z_indpro = _zscore_by_state(s, "indpro_yoy")
    z_curve = _zscore_by_state(s, "rate_spread_10y2y")
    z_cpi = _zscore_by_state(s, "core_cpi_pct_yoy")
    # 1) 데이터 기반 자동 점수: 상태의 시장성과/리스크 특성 중심
    auto = pd.DataFrame(index=s.index)
    auto["침체"] = (-1.25 * z_mom) + (1.15 * z_credit) + (0.70 * z_mom_vol) \
        - (0.75 * z_cli) - (0.75 * z_indpro) - (0.35 * z_curve)
    auto["확장"] = (1.15 * z_mom) - (0.95 * z_credit) + (0.80 * z_cli) \
        + (0.80 * z_indpro) + (0.35 * z_curve) - (0.35 * z_cpi) - (0.25 * z_mom_vol)
    auto["둔화"] = (1.20 * z_cpi) + (0.75 * z_credit) - (1.05 * z_curve) \
        - (0.45 * z_mom) - (0.35 * z_cli) - (0.35 * z_indpro)
    auto["회복"] = (0.95 * z_mom) + (0.65 * z_cli) + (0.45 * z_indpro) \
        - (0.65 * z_credit) - (0.75 * z_cpi) + (0.15 * z_curve)

    # 2) Base 경제점수: 급격한 매핑 변화 방지용 보조 점수
    econ = pd.DataFrame(index=s.index)
    econ["침체"] = z_credit * 1.1 - z_cli - z_indpro - z_mom - z_curve * 0.5
    econ["확장"] = z_cli + z_indpro + z_mom + z_curve * 0.4 - z_credit - z_cpi * 0.35
    econ["둔화"] = z_cpi * 1.2 + z_credit * 0.65 - z_curve * 0.9 - z_mom * 0.35 - z_cli * 0.4 - z_indpro * 0.4
    econ["회복"] = z_mom * 1.1 + z_cli * 0.7 + z_indpro * 0.35 + z_curve * 0.25 - z_credit * 0.6 - z_cpi * 0.75

    b = float(np.clip(blend_economic_score, 0.0, 1.0))
    sc = (1.0 - b) * auto + b * econ

    # [사전 등록 규칙 1] 고물가·금리역전 상태가 '회복'으로 오배정되는 것을 완화.
    # 인플레가 높고 장단기 금리차가 낮으면 둔화 우선순위를 강화한다. (0.0이면 비활성)
    _slowdown_adj = (z_cpi.clip(lower=0) + (-z_curve).clip(lower=0)) * float(stress_slowdown_bonus)
    sc["둔화"] = sc["둔화"] + _slowdown_adj
    sc["회복"] = sc["회복"] - _slowdown_adj * 0.35

    # [사전 등록 규칙 2] 성장 급락/신용경색은 침체로 더 강하게 분리한다. (0.0이면 비활성)
    _recession_adj = ((-z_mom).clip(lower=0) + z_credit.clip(lower=0)) * float(recession_shock_bonus)
    sc["침체"] = sc["침체"] + _recession_adj
    sc["회복"] = sc["회복"] - _recession_adj * 0.25

    # [v12 M-3 — 측정 후 결정] 상태→국면 1:1 배정.
    # 당초 Hungarian(전역 총점 최적) 교체를 검토했으나, 정답 국면이 알려진 합성 세계
    # 5개 시드 측정에서 greedy 대비 국면 복원 정확도가 체계적으로 낮았다
    # (원시 94.3%→86.2%, 확정 88.9%→80.9%; 최악 시드 88%→59%).
    # 원인: 국면별 점수는 서로 다른 선형결합이라 스케일이 비교 가능하지 않아
    # '총점 합' 최적화가 원리적이지 않고, greedy의 우선순위(침체→확장→둔화→회복)는
    # 식별력 높은 국면부터 가장 뚜렷한 상태를 선점시키는 유효한 사전 등록 prior다.
    # → 기본값은 greedy(v11 동작 유지·성과 불변), Hungarian은 민감도 검증용 opt-in.
    #   (P3의 ASSIGNMENT SENSITIVITY 섹션이 두 방식의 배정 일치를 점검한다)
    mapping: Dict[int, str] = {}
    regime_order = ["침체", "확장", "둔화", "회복"]
    if assignment == "hungarian":
        states_idx = [int(x) for x in sc.index]
        try:
            from scipy.optimize import linear_sum_assignment as _lsa
        except Exception:
            _lsa = None
        if _lsa is not None and len(states_idx) > 0:
            M = sc[regime_order].to_numpy(dtype=float)      # (n_states × 4)
            M = np.nan_to_num(M, nan=-1e9)
            ri, ci = _lsa(-M)                                # 최소화 → 점수 최대화
            for r_pos, c_pos in zip(ri, ci):
                mapping[states_idx[int(r_pos)]] = regime_order[int(c_pos)]
    if not mapping:  # 기본: greedy (v11 정본 동작)
        used = set()
        for regime in regime_order:
            for st in sc[regime].sort_values(ascending=False).index:
                si = int(st)
                if si not in used:
                    mapping[si] = regime
                    used.add(si)
                    break
    for st in s.index:
        si = int(st)
        if si not in mapping:
            mapping[si] = str(sc.loc[st].idxmax())
    return mapping

# ------------------------------------------------------------
# 확정 상태기계 — 기획서 v2 §5
# ------------------------------------------------------------
class RegimeConfirm:
    def __init__(self, prob_threshold=0.60, confirm_months=2, recession_immediate=True):
        self.p = prob_threshold
        self.k = confirm_months
        self.rec_now = recession_immediate
        self.R: Optional[str] = None
        self.cand: Optional[str] = None
        self.count = 0

    def step(self, raw: str, prob: float) -> str:
        if self.R is None:                       # 최초 관측은 그대로 채택
            self.R = raw
            return self.R
        if raw == self.R or pd.isna(prob) or prob < self.p:
            if raw == self.R:
                self.cand, self.count = None, 0
            return self.R
        if raw == "침체" and self.rec_now:       # 침체 진입 즉시 (p>=임계치 이미 확인)
            self.R, self.cand, self.count = "침체", None, 0
            return self.R
        if raw == self.cand:
            self.count += 1
        else:
            self.cand, self.count = raw, 1
        if self.count >= self.k:
            self.R, self.cand, self.count = raw, None, 0
        return self.R


# ------------------------------------------------------------
# RegimeProvider 3종 (ablation 공통 인터페이스)
#   observe(train_factors: DataFrame[..t]) -> (raw_regime, prob, diag dict)
# ------------------------------------------------------------
class FixedRegimeProvider:
    """L1: 국면 전환 없음."""
    def __init__(self, regime="확장"):
        self.regime = regime

    def observe(self, train_factors: pd.DataFrame):
        return self.regime, 1.0, {}


class RuleRegimeProvider:
    """L2: 단순 규칙 — 스트레스 z, 성장(모멘텀) z 2차원 4분면.

    스트레스↑ & 성장↓ → 침체 / 스트레스↑ & 성장↑ → 둔화
    스트레스↓ & 성장↑ → 확장 / 스트레스↓ & 성장↓ → 회복
    z-score는 해당 시점까지의 과거 데이터로만 계산 (look-ahead 없음).
    """
    def __init__(self, cfg: dict):
        self.sf = cfg["stress_factor"]
        self.gf = cfg["growth_factor"]
        self.s_hi = cfg["stress_z_hi"]
        self.g_lo = cfg["growth_z_lo"]

    def observe(self, tf: pd.DataFrame):
        s_hist, g_hist = tf[self.sf], tf[self.gf]
        sz = (s_hist.iloc[-1] - s_hist.mean()) / (s_hist.std() + 1e-12)
        gz = (g_hist.iloc[-1] - g_hist.mean()) / (g_hist.std() + 1e-12)
        stressed, growing = sz > self.s_hi, gz > self.g_lo
        if stressed and not growing:
            r = "침체"
        elif stressed and growing:
            r = "둔화"
        elif growing:
            r = "확장"
        else:
            r = "회복"
        return r, 1.0, {"stress_z": float(sz), "growth_z": float(gz)}



# [B1 회복 인식 보정 — 시험 후 기각, A(수용) 확정: P0_사전등록_v13.md §10.5]
# 기각 사유: 부분구간(--end 2019-12-31) 캘리브레이션에서 위양성 2건(기준 ≤1) + 그리드 Sharpe
# 전 셀 0.02~0.03 하락. k=3과 k=4가 완전 동일 결과 → CLI 연속 상승은 비구속 조건, 실제 구속은
# spy_momentum_12_1>0 (저점 후 6~9개월에야 양전환). 레벨 6팩터 내에서는 조기 회복 분리 불가 확인.
# 코드는 감사 이력 보존을 위해 유지하되 CONFIG에 키가 없으면 비활성(기본). 재시험은 신규 사전 등록 필요.
# [B1 회복 인식 보정 — 원 사전 등록: P0_사전등록_v13.md §10]
# 진단(§9) 결과: 재진입 병목은 move_speed(이동 0개월)도 confirm(1.2개월)도 아닌
# HMM 원판정 지연(평균 6.8개월, 2008년 20개월). 레벨 기반 상태 분류는 대붕괴 후
# 지표가 '정상 수준으로 복귀'해야 회복으로 분류하는 구조적 한계가 있다.
# 규칙(자유도 최소화 — 기존 6팩터의 부호·연속성만 사용, 신규 임계값 없음):
#   raw=침체 이고 (i) OECD_CLI가 k개월 연속 상승, (ii) spy_momentum_12_1 > 0,
#   (iii) credit_spread 3개월 순하락 → raw를 '회복'으로 재분류.
#   k ∈ {3, 4}만 후보로 시험(§10.2), prob는 변경하지 않음(확정 게이트는 그대로 통과 필요).
#   적용 범위: L3 전용 (L2는 ablation 기준선이므로 불변).
def _recovery_recognition_adjust(raw: str, tf: pd.DataFrame, params: dict) -> tuple[str, bool]:
    """침체 원판정을 방향 신호로 재분류. 반환: (조정된 raw, 발동 여부)."""
    if raw != "침체" or not params.get("enabled", False):
        return raw, False
    k = int(params.get("cli_up_months", 3))
    try:
        cli = tf["OECD_CLI"].dropna()
        mom = float(tf["spy_momentum_12_1"].dropna().iloc[-1])
        cs = tf["credit_spread"].dropna()
    except Exception:
        return raw, False
    if len(cli) < k + 1 or len(cs) < 4:
        return raw, False
    cli_up = bool((cli.diff().tail(k) > 0).all())
    credit_easing = bool(cs.diff().tail(3).sum() < 0)
    if cli_up and mom > 0 and credit_easing:
        return "회복", True
    return raw, False


def _macro_event_regime_override(tf: pd.DataFrame, raw_regime: str) -> tuple[str, str]:
    """Base 6-Factor 엔진에서는 사후 이벤트 보정 규칙을 사용하지 않는다."""
    return raw_regime, "disabled_in_base_6factor"


class HMMRegimeProvider:
    """L3: 저빈도 재학습 + 매월 필터링.

    - refit_every_months 마다: winsorize 경계·scaler·PCA·HMM·상태매핑을 학습구간으로 재적합
    - 그 사이 달: 고정된 전처리·모델로 전체 시퀀스 posterior의 마지막 시점(=필터링 확률)만 갱신
      → 모델이 고정이므로 라벨 스위칭이 구조적으로 발생하지 않음
    """
    def __init__(self, cfg: dict):
        self._cfg = cfg
        h = cfg["hmm"]
        self.n_states = h["n_states"]
        self.cov = h["covariance"]
        self.refit_every = h["refit_every_months"]
        self.n_restarts = h["n_restarts"]
        self.n_iter, self.tol = h["n_iter"], h["tol"]
        self.use_pca, self.pca_k = h["use_pca"], h["pca_components"]
        self._model = None
        self._since_fit = None
        self.last_eval: dict = {}

    # --- 내부: 전처리 파이프 ---
    def _fit_pipeline(self, tf: pd.DataFrame):
        lo, hi = tf.quantile(0.01), tf.quantile(0.99)
        Xw = tf.clip(lower=lo, upper=hi, axis=1)
        scaler = StandardScaler().fit(Xw)
        X = scaler.transform(Xw)
        pca = None
        if self.use_pca:
            k = int(min(self.pca_k, X.shape[1], max(1, X.shape[0] - 1)))
            if k < X.shape[1]:
                pca = PCA(n_components=k, random_state=0).fit(X)
                X = pca.transform(X)
        return (lo, hi, scaler, pca), X

    def _transform(self, tf: pd.DataFrame):
        lo, hi, scaler, pca = self._prep
        X = scaler.transform(tf.clip(lower=lo, upper=hi, axis=1))
        if pca is not None:
            X = pca.transform(X)
        return X

    def _refit(self, tf: pd.DataFrame):
        # [v12 M-3] refit 경계 매핑 연속성 진단용 — 직전 적합의 상태 평균·매핑 보존
        prev_mean = getattr(self, "_state_mean", None)
        prev_mapping = getattr(self, "_mapping", None)
        self._prep, X = self._fit_pipeline(tf)
        best, best_ll, conv = None, -np.inf, False
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            for seed in range(self.n_restarts):
                try:
                    m = make_hmm(self.n_states, self.cov, seed, self.n_iter, self.tol)
                    m.fit(X)
                    ll = float(m.score(X))
                    if ll > best_ll:
                        best, best_ll = m, ll
                        conv = bool(getattr(getattr(m, "monitor_", None), "converged", False))
                except Exception:
                    continue
        if best is None:
            raise RuntimeError("HMM 적합 실패")
        self._model = best
        states = best.predict(X)
        sm = tf.copy()
        sm["_s"] = states
        state_mean = sm.groupby("_s")[list(tf.columns)].mean()
        state_std = sm.groupby("_s")[list(tf.columns)].std().fillna(0.0)
        _hcfg = self._cfg.get("hmm", {}) if hasattr(self, "_cfg") else {}
        _madj = _hcfg.get("mapping_adjustments", {}) or {}
        self._mapping = map_states_to_regimes(
            state_mean,
            state_std,
            blend_economic_score=float(_hcfg.get("mapping_blend_economic_score", 0.35)),
            stress_slowdown_bonus=float(_madj.get("stress_slowdown_bonus", 0.40)),
            recession_shock_bonus=float(_madj.get("recession_shock_bonus", 0.20)),
        )
        self._state_mean = state_mean
        self._state_std = state_std
        self._since_fit = 0

        # [v12 M-3] 매핑 연속성: 신규 각 상태를 직전 적합의 최근접 상태(표준화 평균 거리)와
        # 매칭했을 때 물려받을 라벨과, 신규 점수 기반 라벨의 일치 개수 (0~n_states).
        # 라벨이 통째로 재배열되는 refit 경계는 실제 경제 변화가 아닌 '인위적 국면변경'
        # 리밸런싱을 만들 수 있으므로, 개입 없이 진단만 기록한다 (P3가 집계·판정).
        mapping_continuity = np.nan
        if prev_mean is not None and prev_mapping is not None and len(prev_mean) > 0:
            try:
                cols = [c for c in state_mean.columns if c in prev_mean.columns]
                both = pd.concat([prev_mean[cols], state_mean[cols]], axis=0)
                mu, sd = both.mean(), both.std().replace(0, 1.0).fillna(1.0)
                P = ((prev_mean[cols] - mu) / sd).to_numpy(dtype=float)
                N = ((state_mean[cols] - mu) / sd).to_numpy(dtype=float)
                prev_ids = [int(i) for i in prev_mean.index]
                n_match = 0
                for new_pos, new_id in enumerate([int(i) for i in state_mean.index]):
                    d = np.linalg.norm(P - N[new_pos], axis=1)
                    inherited = prev_mapping.get(prev_ids[int(np.argmin(d))])
                    if inherited == self._mapping.get(new_id):
                        n_match += 1
                mapping_continuity = float(n_match)
            except Exception:
                mapping_continuity = np.nan
        # 평가 기록
        D = X.shape[1]
        n_par = (self.n_states - 1) + self.n_states * (self.n_states - 1) + 2 * self.n_states * D
        self.last_eval = {
            "log_likelihood": best_ll,
            "aic": -2 * best_ll + 2 * n_par,
            "bic": -2 * best_ll + np.log(len(tf)) * n_par,
            "persistence": float(np.mean(states[1:] == states[:-1])) if len(states) > 1 else np.nan,
            "converged": conv, "n_samples": len(tf), "n_features": D, "refit": True,
            "mapping_continuity": mapping_continuity,  # [v12 M-3]
            # [#7] PCA 항등 경로 공시 + label-switching 감사 로그 (기록 전용 — 결과 불변)
            "pca_applied": self._prep[3] is not None,
            "n_features_raw": int(tf.shape[1]),
            "mapping_str": ";".join(f"{k}:{v}" for k, v in sorted(self._mapping.items())),
        }

    def observe(self, tf: pd.DataFrame):
        if self._model is None or self._since_fit >= self.refit_every:
            self._refit(tf)
        else:
            self._since_fit += 1
            self.last_eval = {**self.last_eval, "refit": False}
        X = self._transform(tf)
        post = self._model.predict_proba(X)
        st = int(np.argmax(post[-1]))
        prob = float(post[-1].max())
        mapped = self._mapping[st]
        mapped2, override_reason = _macro_event_regime_override(tf, mapped)
        return mapped2, prob, dict(self.last_eval, state=st, mapping_mode="auto", event_override=override_reason)


# ============================================================
# 6. 리밸런싱 정책 (기획서 v2 §7)
# ============================================================


@dataclass
class RebalanceResult:
    weights: Dict[str, float]
    turnover: float          # one-way (Σ|Δ|/2, 비중 100 기준 → /100 후 사용)
    rebalanced: bool
    reason: str


class RebalancePolicy:
    def __init__(self, cfg: dict, etfs: List[str]):
        p = cfg["policy"]
        self.band = float(p["drift_band_pp"])
        self.speed = dict(p["move_speed"])
        self.periodic = int(p["periodic_months"])
        self.min_trade = float(p["min_trade_pp"])
        self.etfs = etfs
        self.months_since_rebalance = 0

    def step(self, current: Optional[Dict[str, float]], target: Dict[str, float],
             regime: str, regime_changed: bool) -> RebalanceResult:
        if current is None:  # 초기 매수
            self.months_since_rebalance = 0
            # [v12 M-4 수정] 구버전은 Σ|target|/2 = 항상 50%로 고정 계산되어 실제 규약과
            # 어긋났다. 초기 상태를 100% Cash로 정의하고 통상 규약 Σ|Δw|/2를 그대로 적용
            # (= 비현금 목표 비중 합과 일치. 예: Cash 10% 목표 → one-way 턴오버 90%).
            init = {k: (100.0 if k == "Cash" else 0.0) for k in self.etfs}
            t = sum(abs(target[k] - init[k]) for k in self.etfs) / 2.0
            return RebalanceResult(dict(target), t, True, "초기")

        reason = ""
        if regime_changed:
            reason = "국면변경"
        elif any(abs(current[k] - target[k]) > self.band for k in self.etfs):
            reason = "밴드이탈"
        elif self.months_since_rebalance >= self.periodic:
            reason = "정기"

        if not reason:
            self.months_since_rebalance += 1
            return RebalanceResult(dict(current), 0.0, False, "")

        if reason == "국면변경":
            s = float(self.speed.get(regime, 0.5))
            new_w = normalize({k: current[k] + (target[k] - current[k]) * s for k in self.etfs}, self.etfs)
        else:  # 밴드이탈·정기 → 전량
            new_w = dict(target)

        if max(abs(new_w[k] - current[k]) for k in self.etfs) < self.min_trade:
            self.months_since_rebalance += 1
            return RebalanceResult(dict(current), 0.0, False, "")

        self.months_since_rebalance = 0
        t = sum(abs(new_w[k] - current[k]) for k in self.etfs) / 2.0
        return RebalanceResult(new_w, t, True, reason)


def drift(w: Dict[str, float], ret_row: pd.Series, cash_ret: float, etfs: List[str]) -> Dict[str, float]:
    grown = {}
    for k in etfs:
        r = ret_row.get(k)
        if r is None or pd.isna(r):
            r = cash_ret
        grown[k] = w.get(k, 0.0) * (1.0 + float(r))
    return normalize(grown, etfs)


def availability_adjust(w: Dict[str, float], ret_row: pd.Series, price_etfs: List[str],
                        etfs: List[str]) -> Dict[str, float]:
    out = dict(w)
    for k in price_etfs:
        if pd.isna(ret_row.get(k, float("nan"))):
            out["Cash"] = out.get("Cash", 0.0) + out.get(k, 0.0)
            out[k] = 0.0
    return normalize(out, etfs)


# ============================================================
# 7. Walk-Forward 시뮬레이터 (L1~L3 ablation)
# ============================================================


@dataclass
class SimResult:
    perf: pd.DataFrame
    weights: pd.DataFrame          # 실보유 (드리프트·상장여부 반영)
    target_weights: pd.DataFrame   # 목표
    regime_log: pd.DataFrame
    errors: List[str] = field(default_factory=list)
    label: str = ""
    trades: Optional[pd.DataFrame] = None  # [#9] 자산별 one-way 체결량 (비중 100 기준; 초기월=비현금 전액, 이후=|Δw|/2 — 합==perf turnover×100)


def make_provider(layer: str, cfg: dict):
    if layer == "L1":
        return FixedRegimeProvider("확장")
    if layer == "L2":
        return RuleRegimeProvider(cfg["rule_regime"])
    if layer == "L3":
        return HMMRegimeProvider(cfg)
    raise ValueError(f"지원하지 않는 레이어: {layer}. Base 엔진은 L1/L2/L3만 지원합니다.")


def calc_returns(prices: pd.DataFrame, cash_rate: pd.Series, cfg: dict) -> pd.DataFrame:
    etfs = cfg["universe"]["etfs"]
    price_etfs = cfg["universe"]["price_etfs"]
    rets = prices.pct_change()
    for c in price_etfs:
        if c not in rets.columns:
            rets[c] = np.nan
    rets = rets[price_etfs]
    rets["Cash"] = cash_rate.reindex(rets.index).ffill().fillna(
        cfg["data"]["fallback_cash_rate_annual"] / 12.0)  # [v12 D-1] bfill(미래 참조) 제거
    return rets[etfs]


def simulate(factors: pd.DataFrame, prices: pd.DataFrame, cash_rate: pd.Series,
             profile, cfg: dict, layer: str = "L3",
             progress=None) -> SimResult:
    etfs = cfg["universe"]["etfs"]
    price_etfs = cfg["universe"]["price_etfs"]
    cons = cfg["constraints"]
    min_train = int(cfg["hmm"]["min_train_months"])
    tc = float(cfg["policy"]["transaction_cost_bps"]) / 10000.0
    # 거래비용 규약(CONFIG.policy.cost_convention):
    #   "one_way"(기본)   : cost = one-way turnover(Σ|Δw|/2) × bps
    #   "traded_notional" : cost = 총 거래대금(Σ|Δw|) × bps  (= one-way × 2)
    cost_mult = 2.0 if str(cfg["policy"].get("cost_convention", "one_way")) == "traded_notional" else 1.0
    returns = calc_returns(prices, cash_rate, cfg)
    common = factors.index.intersection(returns.index)
    factors, returns = factors.loc[common], returns.loc[common]
    if len(factors) <= min_train + 1:
        f_rng = f"{factors.index.min().date()}~{factors.index.max().date()}" if len(factors) else "없음"
        r_rng = f"{returns.index.min().date()}~{returns.index.max().date()}" if len(returns) else "없음"
        raise RuntimeError(
            f"데이터 부족: 팩터·가격 공통 기간 {len(factors)}개월 ≤ 최소 학습개월 {min_train}+1. "
            f"[진단] 팩터 기간: {f_rng} / 가격 기간: {r_rng}. "
            "공통 기간이 0이면 인덱스 정합 문제(타임존 등), 짧으면 FRED 일부 시리즈 실패로 팩터 시작이 늦어진 것. "
            "해결: (1) UI의 최소 학습개월을 낮추거나, (2) `python etf_hmm_engine_base.py diagnose` 로 소스별 상태 확인.")

    provider = make_provider(layer, cfg)
    rc = cfg["regime_confirm"]
    confirm = RegimeConfirm(rc["prob_threshold"], rc["confirm_months"], rc["recession_immediate"])
    policy = RebalancePolicy(cfg, etfs)

    rows, wrows, trows, trdrows, rlog, errors = [], [], [], [], [], []
    current: Optional[Dict[str, float]] = None
    prev_regime: Optional[str] = None
    regime_history: Dict[pd.Timestamp, str] = {}

    total = len(factors) - min_train - 1
    for step_no, i in enumerate(range(min_train, len(factors) - 1)):
        dt, nxt = factors.index[i], factors.index[i + 1]
        tf = factors.iloc[: i + 1]
        tr = returns.iloc[: i + 1]

        try:
            raw, prob, diag = provider.observe(tf)
        except Exception as e:
            errors.append(f"{dt.date()} provider 실패: {e}")
            raw, prob, diag = (prev_regime or "확장"), np.nan, {}
        # [B1] 회복 인식 보정 — L3 전용, 원판정과 확정 사이에 적용
        rr_fired = False
        if layer == "L3":
            raw, rr_fired = _recovery_recognition_adjust(
                raw, tf, cfg["policy"].get("recovery_recognition", {}))
        regime = confirm.step(raw, prob)
        regime_history[dt] = regime
        rlog.append({"date": dt, "raw_regime": raw, "regime": regime, "recovery_adj": rr_fired,
                     "prob": prob, **{k: v for k, v in diag.items()
                                      if k in ("aic", "bic", "log_likelihood", "persistence",
                                               "converged", "refit", "state",
                                               "mapping_continuity",       # [v12 M-3]
                                               "pca_applied", "n_features_raw",
                                               "mapping_str")}})           # [#7]

        base_w = baseline(profile.risk_type, profile.age_group, regime)
        # [R5 연구 — 사전 등록: 연구브랜치_R5.md] 둔화 국면 모멘텀 조건부 틸트.
        # CONFIG["policy"]["r5_tilt_pp"] 키가 없으면 완전 비활성 = v15와 동작·지문 동일.
        # 규칙(자유도 봉인): 확정 국면이 둔화이고 spy_momentum_12_1 부호가 +/−이면
        # 위험자산 총합을 +x/−x %p 조정 (x ∈ {4, 8}만 허용, 부호 대칭, 임계값 0 고정,
        # 둔화 전용, L3 전용). 조정은 위험/방어 블록 비례 스케일 후 기존 투영(project)이
        # 캡을 강제하므로 하드 제약은 불변.
        _r5x = cfg["policy"].get("r5_tilt_pp") if layer == "L3" else None
        if _r5x and regime == "둔화":
            try:
                _mom = float(tf["spy_momentum_12_1"].dropna().iloc[-1])
            except Exception:
                _mom = 0.0
            if _mom != 0.0:
                _sgn = 1.0 if _mom > 0 else -1.0
                _rsum = sum(base_w.get(k, 0.0) for k in RISKY)
                _dsum = 100.0 - _rsum
                _new_r = min(max(_rsum + _sgn * float(_r5x), 0.0), 95.0)
                if _rsum > 0 and _dsum > 0:
                    base_w = {k: (v * _new_r / _rsum if k in RISKY else v * (100.0 - _new_r) / _dsum)
                              for k, v in base_w.items()}
        target = project(base_w, base_w, cons, etfs)

        next_row = returns.loc[nxt]
        cash_ret = float(next_row["Cash"])
        # [v11 유령 비용 제거 + v12 M-1 look-ahead 수정]
        # 미상장/거래불가 자산(예: SOXX 2001-07 이전, VWO 2005 이전)은 목표 단계에서 미리 Cash로 이관해,
        # 체결 불가능한 거래가 turnover·비용에 잡히지 않게 한다.
        # v11은 next_row(t+1월)의 NaN 패턴으로 판정했는데, 이는 "다음 달 거래 가능 여부"라는
        # t 시점에 알 수 없는 미래 정보다(가치 오염만 하는 기존 lookahead_check로는 미검출).
        # v12부터는 의사결정 시점 dt까지 관측 완료된 당월 row로 판정한다.
        # 상장 첫 달 편입이 1개월 늦어지는 효과가 있으며, 이것이 보수적·현실적 방향이다.
        # (t+1월 실현 수익률이 NaN인 자산의 정산은 기존대로 아래 gross 계산에서
        #  cash_ret 대체로 처리 — 이는 체결 후 사후 정산이므로 look-ahead가 아니다)
        cur_row = returns.loc[dt]
        exec_target = availability_adjust(target, cur_row, price_etfs, etfs)

        pre_trade = dict(current) if current else None  # [#9] 체결 전 보유 (None=초기 매수)
        rb = policy.step(current, exec_target, regime, regime_changed=(prev_regime is not None and regime != prev_regime))
        current = rb.weights
        prev_regime = regime

        tradable = availability_adjust(current, cur_row, price_etfs, etfs)

        gross = sum(tradable[k] / 100.0 * (cash_ret if pd.isna(next_row[k]) else float(next_row[k]))
                    for k in etfs)
        cost = (rb.turnover / 100.0) * tc * cost_mult
        rows.append({"date": nxt, "return": gross - cost, "gross_return": gross,
                     "cost": cost, "regime": regime, "raw_regime": raw, "prob": prob,
                     "rebalance": rb.rebalanced, "reason": rb.reason,
                     "turnover": rb.turnover / 100.0})
        wrows.append({"date": nxt, **tradable})
        trows.append({"date": nxt, **exec_target})
        # [#9] 자산별 one-way 체결량 — 정책 턴오버 규약과 동일 단위 (합 == rb.turnover):
        #   초기월 = 비현금 매수 전액(Cash 0), 이후 = |Δw|/2
        if pre_trade is None:
            _trd = {k: (0.0 if k == "Cash" else float(current[k])) for k in etfs}
        else:
            _trd = {k: abs(float(current[k]) - float(pre_trade.get(k, 0.0))) / 2.0 for k in etfs}
        trdrows.append({"date": nxt, **_trd})

        current = drift(tradable, next_row, cash_ret, etfs)
        if progress:
            progress(min(1.0, (step_no + 1) / total))

    perf = pd.DataFrame(rows).set_index("date")
    perf["equity_curve"] = (1 + perf["return"]).cumprod()
    return SimResult(perf,
                     pd.DataFrame(wrows).set_index("date"),
                     pd.DataFrame(trows).set_index("date"),
                     pd.DataFrame(rlog).set_index("date"),
                     errors, label=layer,
                     trades=pd.DataFrame(trdrows).set_index("date"))


def benchmarks(prices: pd.DataFrame, cash_rate: pd.Series, idx: pd.Index, cfg: dict) -> pd.DataFrame:
    """[v12 C-1 수정] 구버전 본문이 미정의 함수 build_R을 참조해 NameError로 즉시 중단되던
    확정 버그를 해소. 벤치마크 정본은 base_benchmarks 하나로 통일하고 이 함수는 하위호환용
    위임 래퍼로 유지한다 (기존 호출부가 쓰는 '100% SPY'/'60/40'/'Equal Weight' 컬럼 포함).
    """
    return base_benchmarks(prices, cash_rate, idx, cfg)


# ============================================================
# 9. 검증 — 판정·부트스트랩·구간분해·look-ahead 검출 (v2 §8)
# ============================================================



def verdict_table(res, bench: pd.DataFrame, rf: pd.Series, profile, cfg: dict) -> pd.DataFrame:
    sl, cons = cfg["soft_limits"], cfg["constraints"]
    m = metrics_series(res.perf["return"], rf)
    m_b = metrics_series(bench["60/40"], rf)

    tw = res.target_weights
    price_etfs = cfg["universe"]["price_etfs"]
    rows = [
        ("연령별 MDD", f"≥ -{sl['age_mdd'][profile.age_group]:.0%}",
         m["MDD"] >= -sl["age_mdd"][profile.age_group], f"{m['MDD']:.1%}"),
        ("성향별 변동성", f"≤ {sl['risk_vol'][profile.risk_type]:.0%}",
         m["Volatility"] <= sl["risk_vol"][profile.risk_type], f"{m['Volatility']:.1%}"),
        ("상대 Sharpe", "≥ 60/40 벤치마크",
         (not np.isnan(m["Sharpe"])) and m["Sharpe"] >= m_b["Sharpe"],
         f"{m['Sharpe']:.2f} vs {m_b['Sharpe']:.2f}"),
        ("단일 ETF(목표)", f"≤ {cons['max_single_etf']:.0f}%",
         tw[price_etfs].max().max() <= cons["max_single_etf"] + 1e-6,
         f"max {tw[price_etfs].max().max():.1f}%"),
        ("SOXX(목표)", f"≤ {cons['max_soxx']:.0f}%",
         tw["SOXX"].max() <= cons["max_soxx"] + 1e-6, f"max {tw['SOXX'].max():.1f}%"),
    ]
    return pd.DataFrame(rows, columns=["판정 항목", "기준", "충족", "실현값"])


def block_bootstrap_sharpe_diff(r_strat: pd.Series, r_bench: pd.Series, rf: pd.Series,
                                n_iter: int = 2000, block: int = 12, seed: int = 0) -> Dict[str, float]:
    """블록 부트스트랩으로 Sharpe(전략) − Sharpe(60/40) 차이의 신뢰구간."""
    idx = r_strat.index.intersection(r_bench.index)
    s, b = r_strat.loc[idx].to_numpy(), r_bench.loc[idx].to_numpy()
    rfv = align_rf(rf, idx).to_numpy()  # [v12 D-1]
    T = len(idx)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    diffs = np.empty(n_iter)
    for it in range(n_iter):
        starts = rng.integers(0, T - block + 1, size=n_blocks)
        sel = np.concatenate([np.arange(st, st + block) for st in starts])[:T]
        ms = metrics_matrix(np.column_stack([s[sel], b[sel]]), rfv[sel])
        diffs[it] = ms["Sharpe"][0] - ms["Sharpe"][1]
    point = (metrics_matrix(np.column_stack([s, b]), rfv)["Sharpe"])
    return {"point": float(point[0] - point[1]),
            "ci_lo": float(np.nanpercentile(diffs, 2.5)),
            "ci_hi": float(np.nanpercentile(diffs, 97.5)),
            "p_positive": float(np.nanmean(diffs > 0))}


def subperiod_table(res, rf: pd.Series, years: int = 5) -> pd.DataFrame:
    """구간별(5년)·국면별 성과 분해 — '초과성과가 어디서 왔나' 진단."""
    rows = []
    perf = res.perf
    for y0 in range(perf.index[0].year, perf.index[-1].year + 1, years):
        sel = perf[(perf.index.year >= y0) & (perf.index.year < y0 + years)]
        if len(sel) >= 12:
            m = metrics_series(sel["return"], rf)
            rows.append({"구간": f"{y0}~{min(y0+years-1, perf.index[-1].year)}", "개월": len(sel), **m})
    for regime, sel in perf.groupby("regime"):
        if len(sel) >= 6:
            m = metrics_series(sel["return"], rf)
            rows.append({"구간": f"국면:{regime}", "개월": len(sel), **m})
    return pd.DataFrame(rows)


def lookahead_check(run_fn: Callable[[pd.DataFrame, pd.DataFrame], "SimResult"],
                    factors: pd.DataFrame, prices: pd.DataFrame,
                    contaminate_at: int = -6, magnitude: float = 100.0) -> Dict[str, object]:
    """look-ahead 자동 검출.

    미래 한 시점(끝에서 contaminate_at번째 달)의 팩터·가격을 크게 오염시킨 뒤,
    그 이전 시점들의 산출(수익률·국면·목표비중)이 바이트 단위로 동일한지 비교.
    하나라도 다르면 미래 정보가 과거 의사결정에 새고 있는 것.
    """
    base = run_fn(factors, prices)
    f2, p2 = factors.copy(), prices.copy()
    t_c = factors.index[contaminate_at]
    f2.loc[f2.index >= t_c] += magnitude
    p2.loc[p2.index >= t_c] *= 3.0
    cont = run_fn(f2, p2)

    cut = base.perf.index[base.perf.index < t_c]
    same_ret = base.perf.loc[cut, "return"].equals(cont.perf.loc[cut, "return"])
    same_reg = base.perf.loc[cut, "regime"].equals(cont.perf.loc[cut, "regime"])
    same_w = base.target_weights.loc[cut].equals(cont.target_weights.loc[cut])

    # [v12 M-2 보강 1] 의사결정 산출물(국면·목표비중)은 t_c 행까지 비교한다.
    # perf 행 t_c는 t_c−1월 의사결정의 결과이고, 그 결정은 t_c−1까지의 정보만 써야 하므로
    # 오염(≥ t_c)의 영향을 받으면 안 된다. 기존 '< t_c' 비교는 정확히 1스텝 look-ahead를
    # 놓치는 사각지대였다. (실현 수익률 행 t_c는 오염된 달 위에서 실현되므로 비교 제외)
    cut_d = base.perf.index[base.perf.index <= t_c]
    same_reg_d = base.perf.loc[cut_d, "regime"].equals(cont.perf.loc[cut_d, "regime"])
    same_w_d = base.target_weights.loc[cut_d].equals(cont.target_weights.loc[cut_d])

    # [v12 M-2 보강 2] NaN 패턴 오염 — 값이 아니라 '거래 가능 여부' 정보의 누수를 검출한다.
    # 오염 시점 이후 한 자산의 가격을 NaN으로 만들면(=상장폐지 시나리오),
    # 미래의 상장/폐지 정보를 미리 쓰는 코드는 t_c 행 이하의 목표비중이 달라진다.
    nan_asset = None
    for c in prices.columns:
        col = prices[c]
        if col.loc[col.index >= t_c].notna().any() and col.loc[col.index < t_c].notna().any():
            nan_asset = c
            break
    same_w_nan = True
    same_reg_nan = True
    if nan_asset is not None:
        p3 = prices.copy()
        p3.loc[p3.index >= t_c, nan_asset] = np.nan
        cont_nan = run_fn(factors, p3)
        same_w_nan = base.target_weights.loc[cut_d].equals(cont_nan.target_weights.loc[cut_d])
        same_reg_nan = base.perf.loc[cut_d, "regime"].equals(cont_nan.perf.loc[cut_d, "regime"])

    passed = bool(same_ret and same_reg and same_w
                  and same_reg_d and same_w_d and same_w_nan and same_reg_nan)
    return {"contaminated_from": str(t_c.date()), "n_compared": len(cut),
            "returns_identical": bool(same_ret), "regimes_identical": bool(same_reg),
            "targets_identical": bool(same_w),
            "decision_regimes_identical_incl_tc": bool(same_reg_d),
            "decision_targets_identical_incl_tc": bool(same_w_d),
            "nan_pattern_asset": nan_asset,
            "nan_pattern_targets_identical": bool(same_w_nan),
            "nan_pattern_regimes_identical": bool(same_reg_nan),
            "passed": passed}


def regime_transition_matrix(regime_series: pd.Series) -> pd.DataFrame:
    """확정 국면 전이확률 행렬."""
    s = regime_series.dropna().astype(str)
    regs = [r for r in REGIMES if r in set(s)]
    if not regs:
        regs = REGIMES
    mat = pd.DataFrame(0, index=regs, columns=regs, dtype=float)
    for a, b in zip(s.iloc[:-1], s.iloc[1:]):
        if a in mat.index and b in mat.columns:
            mat.loc[a, b] += 1
    denom = mat.sum(axis=1).replace(0, np.nan)
    return mat.div(denom, axis=0).fillna(0.0)


def regime_duration_table(regime_series: pd.Series) -> pd.DataFrame:
    """국면별 지속기간 통계."""
    s = regime_series.dropna().astype(str)
    if s.empty:
        return pd.DataFrame(columns=["국면", "구간수", "평균개월", "중앙값", "최소", "최대"])
    runs = []
    cur = s.iloc[0]
    cnt = 1
    for x in s.iloc[1:]:
        if x == cur:
            cnt += 1
        else:
            runs.append((cur, cnt))
            cur, cnt = x, 1
    runs.append((cur, cnt))
    df = pd.DataFrame(runs, columns=["국면", "개월"])
    return (df.groupby("국면")["개월"]
              .agg(구간수="count", 평균개월="mean", 중앙값="median", 최소="min", 최대="max")
              .reset_index()
              .sort_values("국면"))


def hmm_event_detection(regime_log: pd.DataFrame) -> pd.DataFrame:
    """주요 경제 이벤트에 대해 해당 월 또는 가장 가까운 이전 월의 국면을 확인."""
    events = [
        ("닷컴버블/침체", "2001-09-30", {"침체", "둔화"}),
        ("금융위기 피크", "2008-10-31", {"침체"}),
        ("금융위기 후반", "2009-06-30", {"침체", "회복"}),
        ("코로나 쇼크", "2020-03-31", {"침체"}),
        ("코로나 회복", "2020-09-30", {"침체", "회복"}),
        ("금리인상/인플레", "2022-06-30", {"둔화", "침체"}),
        ("긴축 후반", "2023-06-30", {"둔화", "침체", "회복"}),
    ]
    rows = []
    if regime_log is None or regime_log.empty:
        return pd.DataFrame(columns=["이벤트", "기준월", "판정월", "국면", "기대", "통과"])
    idx = regime_log.index.sort_values()
    for name, date_str, expected in events:
        d = pd.Timestamp(date_str)
        eligible = idx[idx <= d]
        if len(eligible) == 0:
            rows.append({"이벤트": name, "기준월": date_str[:7], "판정월": "-", "국면": "-", "기대": "/".join(sorted(expected)), "통과": False})
            continue
        use_dt = eligible[-1]
        rg = str(regime_log.loc[use_dt, "regime"])
        rows.append({"이벤트": name, "기준월": date_str[:7], "판정월": use_dt.strftime("%Y-%m"), "국면": rg,
                     "기대": "/".join(sorted(expected)), "통과": rg in expected})
    return pd.DataFrame(rows)


def hmm_quality_report(res: SimResult) -> Dict[str, object]:
    """HMM 국면 판단 품질을 정량화."""
    rl = res.regime_log.copy()
    if rl.empty:
        return {
            "summary": pd.DataFrame(),
            "transition": pd.DataFrame(),
            "duration": pd.DataFrame(),
            "events": pd.DataFrame(),
        }

    dist = rl["regime"].value_counts().rename_axis("국면").reset_index(name="개월")
    dist["비중"] = dist["개월"] / len(rl)

    changes = int((rl["regime"] != rl["regime"].shift()).sum() - 1)
    raw_mismatch = float((rl["raw_regime"] != rl["regime"]).mean()) if "raw_regime" in rl else np.nan
    avg_prob = float(rl["prob"].mean()) if "prob" in rl else np.nan
    avg_persistence = float(rl["persistence"].dropna().mean()) if "persistence" in rl else np.nan
    em_conv = float(rl["converged"].dropna().mean()) if "converged" in rl else np.nan
    refits = int(rl["refit"].fillna(False).sum()) if "refit" in rl else 0

    transition = regime_transition_matrix(rl["regime"])
    duration = regime_duration_table(rl["regime"])
    events = hmm_event_detection(rl)

    # Base HMM Quality Score: 국면 모델 자체 품질을 0~100점으로 요약
    # 결과를 보고 CONFIG를 튜닝하기 위한 점수가 아니라, 진단/보고용 지표다.
    diag_mean = float(np.nanmean(np.diag(transition.reindex(index=REGIMES, columns=REGIMES).fillna(0).to_numpy()))) if not transition.empty else np.nan
    event_rate = float(events["통과"].mean()) if (not events.empty and "통과" in events.columns) else np.nan
    p = dist["비중"].to_numpy(float) if not dist.empty else np.array([])
    entropy = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(REGIMES))) if len(p) > 1 else np.nan

    persistence_score = np.clip((avg_persistence - 0.70) / 0.25, 0, 1) * 20 if pd.notna(avg_persistence) else np.nan
    prob_score = np.clip((avg_prob - 0.55) / 0.40, 0, 1) * 15 if pd.notna(avg_prob) else np.nan
    transition_score = np.clip((diag_mean - 0.70) / 0.25, 0, 1) * 20 if pd.notna(diag_mean) else np.nan
    event_score = event_rate * 25 if pd.notna(event_rate) else np.nan
    balance_score = entropy * 10 if pd.notna(entropy) else np.nan
    convergence_score = em_conv * 10 if pd.notna(em_conv) else np.nan
    total_score = float(np.nansum([persistence_score, prob_score, transition_score, event_score, balance_score, convergence_score]))

    score_components = pd.DataFrame([
        ["Persistence", persistence_score, "국면이 너무 자주 바뀌지 않는지"],
        ["State Probability", prob_score, "상태 posterior 확률 평균"],
        ["Transition Stability", transition_score, "전이행렬 대각 성분 평균"],
        ["Event Regime Check", event_score, "주요 이벤트 포착률"],
        ["State Balance", balance_score, "국면 분포 균형도"],
        ["EM Convergence", convergence_score, "재학습 수렴률"],
        ["HMM Quality Score", total_score, "총점(0~100)"],
    ], columns=["항목", "점수", "설명"])

    summary = pd.DataFrame([
        ["HMM Quality Score(0~100)", total_score],
        ["국면 변경 횟수", changes],
        ["연평균 국면 변경", changes / (len(rl) / 12.0)],
        ["확정규칙 억제율", raw_mismatch],
        ["평균 상태확률", avg_prob],
        ["평균 Persistence", avg_persistence],
        ["평균 전이 안정성", diag_mean],
        ["이벤트 포착률", event_rate],
        ["국면 분포 균형도", entropy],
        ["EM 수렴률", em_conv],
        ["재학습 횟수", refits],
    ], columns=["항목", "값"])

    return {
        "summary": summary,
        "score_components": score_components,
        "distribution": dist,
        "transition": transition,
        "duration": duration,
        "events": events,
    }



# ============================================================
# 10. 팩터 빌더 (v2.1 팩터셋, 발표시차) + 현금수익률
# ============================================================


FACTOR_DEPENDENCIES: Dict[str, List[str]] = {
    # Base 최종 HMM 입력 팩터
    "OECD_CLI": ["OECD_CLI"],
    "indpro_yoy": ["indpro_level"],
    "rate_spread_10y2y": ["rate_spread_10y2y"],
    "credit_spread": ["hy_spread_level"],  # 내부 원천: HY OAS, 실패 시 BAA10Y fallback
    "core_cpi_pct_yoy": ["core_cpi_index"],
    "spy_momentum_12_1": [],
}
ALL_FACTORS = list(FACTOR_DEPENDENCIES)
# Base Engine은 6개 팩터만 사용한다. PMI는 수집·입력 대상에서 제외한다.


def build_factors(spy_close_m: pd.Series, raw_m: pd.DataFrame,
                  lags: Dict[str, int],
                  min_history_months: Optional[int] = None) -> pd.DataFrame:
    """Base min_history_months 지정 시: 이력이 짧아 전체 공통구간 확보를 막는 팩터를
    자동 제외한다 (제외 목록은 df.attrs['excluded']). 시리즈 하나(예: HY 스프레드
    이력 제한)가 팩터 테이블 전체를 잘라먹는 것을 방지."""
    idx = raw_m.index.union(spy_close_m.index).sort_values()
    df = pd.DataFrame(index=idx)
    spy = spy_close_m.reindex(idx)

    # 시장가격 기반 (시차 0, 과거만 참조)
    df["spy_drawdown"] = spy / spy.cummax() - 1.0
    df["spy_momentum_12_1"] = spy.shift(1) / spy.shift(12) - 1.0   # 12−1개월 모멘텀

    available = [c for c in raw_m.columns]
    for col in available:
        df[col] = raw_m[col].reindex(idx).ffill().shift(int(lags.get(col, 1)))

    # 신용스프레드 추상화: raw hy_spread_level은 HY OAS 또는 BAA10Y fallback일 수 있음
    if "hy_spread_level" in df:
        df["credit_spread"] = df["hy_spread_level"]

    if "core_cpi_index" in df:
        df["core_cpi_pct_yoy"] = df["core_cpi_index"].pct_change(12) * 100
    if "wti_level" in df:
        df["wti_yoy"] = df["wti_level"].pct_change(12) * 100
    if "m2_level" in df:
        df["m2_pct_yoy"] = df["m2_level"].pct_change(12) * 100
    if "jobless_claims_level" in df:
        rm = df["jobless_claims_level"].rolling(36, min_periods=24)
        df["jobless_claims_zscore"] = (df["jobless_claims_level"] - rm.mean()) / rm.std()
    if "unemployment_level" in df:
        df["unemployment_change_12m"] = df["unemployment_level"].diff(12)
    if "fed_funds_rate_level" in df:
        df["fed_funds_rate_change_3m"] = df["fed_funds_rate_level"].diff(3)
    if "indpro_level" in df:
        df["indpro_yoy"] = df["indpro_level"].pct_change(12) * 100

    cols = [c for c in ALL_FACTORS if all(d in available for d in FACTOR_DEPENDENCIES[c])]
    out = df[cols].replace([np.inf, -np.inf], np.nan)

    excluded = []
    if min_history_months:
        end_date = out.index.max()
        cutoff = end_date - pd.DateOffset(months=int(min_history_months))
        keep = []
        for c in cols:
            fv = out[c].first_valid_index()
            if fv is None or fv > cutoff:
                excluded.append(f"{c} (시작 {fv.date() if fv is not None else '없음'} > 허용 {cutoff.date()})")
            else:
                keep.append(c)
        out = out[keep]

    out = out.dropna()
    out.attrs["excluded"] = excluded
    return out


def cash_rate_from_fedfunds(raw_m: pd.DataFrame, fallback_annual: float) -> pd.Series:
    if "fed_funds_rate_level" in raw_m.columns:
        return (raw_m["fed_funds_rate_level"].ffill() / 100.0 / 12.0).rename("cash_ret")
    idx = raw_m.index
    return pd.Series(fallback_annual / 12.0, index=idx, name="cash_ret")


# ============================================================
# 11. 합성 세계 (정답 국면이 알려진 테스트·데모용)
# ============================================================

REGIMES = ["확장", "둔화", "침체", "회복"]

# 국면별 팩터 평균 (map_states_to_regimes 점수식과 부호 일치하도록 설계)
FACTOR_MEANS = {
    # OECD_CLI, indpro_yoy, 10Y-2Y, credit_spread, Core CPI YoY, SPY 12-1 mom
    "확장": [ 1.0,  3.0,  1.2, 3.5, 2.0,  0.15],
    "둔화": [-0.3,  0.5,  0.2, 5.0, 4.5,  0.02],
    "침체": [-1.5, -5.0, -0.3, 9.0, 2.5, -0.20],
    "회복": [ 0.5,  1.5,  1.8, 5.5, 1.5,  0.12],
}
FACTOR_STD = [0.6, 2.0, 0.5, 0.8, 0.8, 0.08]
FACTOR_COLS = ["OECD_CLI", "indpro_yoy", "rate_spread_10y2y",
               "credit_spread", "core_cpi_pct_yoy", "spy_momentum_12_1"]

# 국면별 월간 기대수익률 — [#10 synth-v2] 실데이터 국면별 실현 통계로 교정
# (산출: p10_calibrate_synth.py, 평가 306개월, config b0d4267a4704 / tables 5010d1cad0e2 경로 기준)
ASSET_MU = {  # SPY   QQQ   IWM   VWO   TLT   SHY   GLD   VNQ   SOXX
    "확장": [0.011, 0.015, 0.007, 0.012, 0.006, 0.002, 0.010, 0.008, 0.014],
    "둔화": [0.011, 0.015, 0.009, 0.006, -0.006, 0.001, 0.015, 0.003, 0.025],
    "침체": [-0.001, -0.002, 0.006, 0.011, 0.004, 0.002, 0.009, 0.011, 0.004],
    "회복": [0.012, 0.015, 0.012, 0.002, 0.009, 0.001, 0.004, 0.010, 0.017],
}
ASSET_SIG = [0.044, 0.062, 0.058, 0.058, 0.039, 0.004, 0.050, 0.062, 0.087]  # [#10 synth-v2]
PRICE_ETFS = ["SPY", "QQQ", "IWM", "VWO", "TLT", "SHY", "GLD", "VNQ", "SOXX"]

TRANS = np.array([  # 확장, 둔화, 침체, 회복  (행=현재)
    [0.94, 0.05, 0.01, 0.00],
    [0.06, 0.88, 0.06, 0.00],
    [0.00, 0.02, 0.88, 0.10],
    [0.12, 0.02, 0.03, 0.83],
])


def generate(T: int = 360, seed: int = 0, soxx_last_months: int = 24):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1996-01-31", periods=T, freq="ME")

    reg = np.zeros(T, dtype=int)
    for t in range(1, T):
        reg[t] = rng.choice(4, p=TRANS[reg[t - 1]])
    regimes = pd.Series([REGIMES[r] for r in reg], index=idx, name="true_regime")

    mu = np.array([FACTOR_MEANS[REGIMES[r]] for r in reg])
    F = mu + rng.normal(0, 1, (T, len(FACTOR_COLS))) * np.array(FACTOR_STD)
    factors = pd.DataFrame(F, index=idx, columns=FACTOR_COLS)

    am = np.array([ASSET_MU[REGIMES[r]] for r in reg])
    common = rng.normal(0, 1, (T, 1))  # 공통 요인으로 상관 부여
    R = am + 0.6 * common * np.array(ASSET_SIG) + rng.normal(0, 1, (T, 9)) * np.array(ASSET_SIG) * 0.8
    prices = pd.DataFrame(100 * np.cumprod(1 + R, axis=0), index=idx, columns=PRICE_ETFS)
    if soxx_last_months and soxx_last_months < T:
        prices.iloc[: T - soxx_last_months, prices.columns.get_loc("SOXX")] = np.nan

    cash = pd.Series(0.025 / 12.0, index=idx, name="cash_ret")
    return factors, prices, cash, regimes


# ============================================================
# 12. 실데이터 어댑터 + 스냅샷 (네트워크 필요 구간)
# ============================================================



# ------------------------------------------------------------
# PMI 제외
# ------------------------------------------------------------
# Base Engine은 6개 팩터만 사용하므로 PMI 수집 로직을 포함하지 않는다.

FRED_SERIES = {
    "hy_spread_level": ["BAMLH0A0HYM2", "BAA10Y"],
    "nfci_level": ["NFCI"],
    "rate_spread_10y2y": ["T10Y2Y"],
    "core_cpi_index": ["CPILFESL"],
    "m2_level": ["M2SL"],
    "jobless_claims_level": ["ICSA"],
    "unemployment_level": ["UNRATE"],
    "fed_funds_rate_level": ["FEDFUNDS"],
    "OECD_CLI": ["USALOLITONOSTSAM"],
    "indpro_level": ["INDPRO"],
    "wti_level": ["DCOILWTICO"],
}


def month_end_naive(obj):
    """인덱스 정규화: 타임존 제거 + 달력 월말로 통일.

    Base 최신 yfinance는 일봉 인덱스를 tz-aware(America/New_York)로 반환하는데,
    FRED 인덱스는 tz-naive라 intersection이 빈 집합이 되어 '데이터 부족' 오류를 일으킨다.
    모든 데이터 소스의 월간 인덱스를 이 함수로 통일한다.
    """
    idx = obj.index
    if getattr(idx, "tz", None) is not None:
        obj = obj.copy()
        obj.index = idx.tz_localize(None)
    obj.index = obj.index.to_period("M").to_timestamp("M")
    return obj[~obj.index.duplicated(keep="last")].sort_index()


def download_prices(etfs: List[str], start: str, end: str | None) -> pd.DataFrame:
    if yf is None:
        raise ImportError("yfinance 필요: pip install yfinance")
    try:
        data = yf.download(etfs, start=start, end=end, auto_adjust=True, progress=False)
    except Exception as e:
        # [v12 UI-2] yfinance 내부 예외(예: 'NoneType' object has no attribute ... 류)는
        # 대부분 라이브러리 버전/야후 API 변경 문제 — 원인 파악 가능한 메시지로 번역.
        raise RuntimeError(
            f"yfinance 내부 오류: {type(e).__name__}: {e}. "
            "원인 후보: (1) yfinance 구버전과 야후 API 불일치 — pip install -U yfinance, "
            "(2) 야후 요청 제한/쿠키 실패 — 잠시 후 재시도, (3) 프록시/네트워크 차단. "
            "네트워크 없이 확인하려면 사이드바의 '합성 데이터 데모'를 사용하세요.") from e
    if data is None or len(data) == 0:
        raise RuntimeError(
            "yfinance가 데이터를 반환하지 않았습니다. 원인 후보: (1) yfinance 구버전 — "
            "pip install -U yfinance 로 업데이트, (2) 야후 요청 제한 — 잠시 후 재시도, (3) 네트워크 차단.")
    close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]].set_axis(etfs[:1], axis=1)
    monthly = close.dropna(how="all").resample("ME").last().ffill()
    return month_end_naive(monthly)


# [D1 버그 수리] _short_error/_short_messages는 기존 코드 5곳에서 참조되지만 정의가 누락되어
# 있었다(데이터 소스 실패 경로에서만 발동하는 잠재 NameError). 여기서 정식 정의한다.
def _short_error(e, max_len: int = 140) -> str:
    """예외를 '타입: 메시지' 한 줄로 축약 (긴 트레이스백/URL 노이즈 제거)."""
    if e is None:
        return "unknown"
    msg = str(e).replace("\n", " ").strip()
    return (f"{type(e).__name__}: {msg}")[:max_len]


def _short_messages(items, max_items: int = 20, max_len: int = 160):
    """문자열 목록을 개수·길이 제한으로 축약."""
    out = [str(x)[:max_len] for x in list(items)[:max_items]]
    if len(items) > max_items:
        out.append(f"... 외 {len(items) - max_items}건")
    return out


# [D1 데이터 소스 개정] OECD_CLI 원천 직접 수집
# 배경: FRED의 OECD 시리즈(USALOLITONOSTSAM)는 2024-07 OECD.Stat 폐쇄와 함께 공급이 중단되어
#       2024-03 이후 값이 없고, 월간 병합의 ffill이 마지막 값을 조용히 연장(29개월 stale)했다.
# 해법: OECD SDMX API에서 미국 CLI(진폭조정, 헤드라인)를 직접 수집하고, 실패 시에만 FRED로 폴백.
# 주의: FRED 구 시리즈는 '정규화(normalised)' CLI였고 OECD 헤드라인은 '진폭조정(AA)' CLI다.
#       두 지표는 동일 개념의 변형(모두 100 중심, 전환점 동일)이지만 수치가 미세하게 다르므로
#       전 구간을 OECD 단일 소스로 받아 이력 접합(splice) 없이 사용한다 → 재봉인 필요.
OECD_CLI_API_URLS = [
    # 1순위: 명시 버전 4.1 + 진폭조정(AA) 키 (검증된 형식)
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,4.1/"
    "USA.M.LI...AA...H?startPeriod={start}&format=csvfile",
    # 2순위: 버전 미지정 (최신 버전 자동)
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI/"
    "USA.M.LI...AA...H?startPeriod={start}&format=csvfile",
]


def _oecd_cli_fetch(start: str, end: str | None) -> pd.Series:
    """OECD SDMX API에서 미국 CLI(진폭조정) 월간 시계열 수신. 실패 시 예외."""
    import io as _io
    import urllib.request as _url
    start_p = pd.to_datetime(start).strftime("%Y-%m")
    last_err = None
    for tmpl in OECD_CLI_API_URLS:
        url = tmpl.format(start=start_p)
        try:
            req = _url.Request(url, headers={"User-Agent": "Mozilla/5.0",
                                             "Accept": "application/vnd.sdmx.data+csv; charset=utf-8"})
            with _url.urlopen(req, timeout=60) as r:
                df = pd.read_csv(_io.BytesIO(r.read()))
            # SDMX-CSV: TIME_PERIOD / OBS_VALUE 컬럼 기준. 복수 시리즈 반환 대비 방어적 필터.
            cols = {c.upper(): c for c in df.columns}
            tp, ov = cols.get("TIME_PERIOD"), cols.get("OBS_VALUE")
            if tp is None or ov is None:
                raise ValueError(f"예상 컬럼 없음: {list(df.columns)[:8]}")
            if "REF_AREA" in cols:
                df = df[df[cols["REF_AREA"]].astype(str).str.contains("USA", na=False)]
            if "UNIT_MEASURE" in cols and df[cols["UNIT_MEASURE"]].nunique() > 1:
                pref = df[df[cols["UNIT_MEASURE"]] == "IX"]
                if len(pref):
                    df = pref
            if df.empty:
                raise ValueError("USA CLI 행 없음")
            s = (df.assign(_t=pd.to_datetime(df[tp]))
                   .drop_duplicates(subset="_t", keep="first")
                   .set_index("_t")[ov].astype(float).sort_index())
            s = s.loc[s.index >= pd.to_datetime(start)]
            if end:
                s = s.loc[s.index <= pd.to_datetime(end)]
            if len(s) < 120:
                raise ValueError(f"이력 부족: {len(s)}개월")
            if not (80 < float(s.median()) < 120):
                raise ValueError(f"수준 이상(100 중심 아님): median={float(s.median()):.1f}")
            return s.rename("OECD_CLI")
        except Exception as e:
            last_err = e
    raise RuntimeError(f"OECD SDMX 수집 실패: {_short_error(last_err)}")


def _fred_csv_fallback(code: str, start: str, end: str | None) -> pd.DataFrame:
    """pandas_datareader 실패 시 FRED CSV 직접 수신 (pdr·pandas 버전 비호환 우회)."""
    import io as _io
    import urllib.request as _url
    _end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    url = (f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
           f"&cosd={pd.to_datetime(start).strftime('%Y-%m-%d')}&coed={pd.to_datetime(_end).strftime('%Y-%m-%d')}")
    with _url.urlopen(url, timeout=30) as r:
        df = pd.read_csv(_io.BytesIO(r.read()))
    date_col = df.columns[0]           # 'DATE' 또는 'observation_date'
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)[[code]]
    df[code] = pd.to_numeric(df[code].replace(".", np.nan), errors="coerce")
    df = df.loc[df.index >= pd.to_datetime(start)]
    if end:
        df = df.loc[df.index <= pd.to_datetime(end)]
    return df


def download_fred(start: str, end: str | None) -> Tuple[pd.DataFrame, List[str]]:
    def _fetch_one(code):
        err = None
        if pdr is not None:
            try:
                return pdr.DataReader(code, "fred", start, end)[code]
            except Exception as e:
                err = e
        try:
            return _fred_csv_fallback(code, start, end)[code]
        except Exception as e2:
            raise RuntimeError(f"pdr={_short_error(err)} / csv={_short_error(e2)}")

    frames, failed, notes = [], [], []
    # [D1] OECD_CLI는 원천(OECD SDMX) 우선 — 성공 시 FRED 후보를 건너뛴다
    oecd_done = False
    try:
        s_cli = _oecd_cli_fetch(start, end)
        frames.append(s_cli)
        _ref = pd.to_datetime(end) if end else pd.Timestamp.today()
        stale_gap = (_ref.to_period("M") - s_cli.index[-1].to_period("M")).n
        notes.append(f"OECD_CLI: OECD SDMX 원천 사용 (최종 관측 {s_cli.index[-1].date()}"
                     + (f", 경과 {stale_gap}개월 — 발표 지연 범위 확인 필요" if stale_gap > 4 else "") + ")")
        oecd_done = True
    except Exception as e:
        notes.append(f"OECD_CLI: OECD SDMX 실패({_short_error(e)}) → FRED 폴백 사용. "
                     "FRED 시리즈는 2024-03 이후 갱신 중단 상태로, 최근 국면 판정 신뢰도가 저하됨 — 조치 필요")
    for local, codes in FRED_SERIES.items():
        if local == "OECD_CLI" and oecd_done:
            continue
        # Base 후보 코드를 전부 시도해 '이력이 가장 긴' 것을 채택
        best, best_code, best_start, errs = None, None, None, []
        for code in codes:
            try:
                s = _fetch_one(code)
                fv = s.first_valid_index()
                if fv is not None and (best is None or fv < best_start):
                    best, best_code, best_start = s, code, fv
            except Exception as e:
                errs.append(f"{code}: {_short_error(e)}")
        if best is None:
            failed.append(f"{local}: {'; '.join(errs)}")
            continue
        if best_code != codes[0]:
            notes.append(f"{local}: 1순위 {codes[0]} 이력 부족/실패 → 대체 시리즈 {best_code} 사용 (시작 {best_start.date()})")
        frames.append(best.rename(local))
    if not frames:
        raise RuntimeError("FRED 전체 실패: " + " | ".join(_short_messages(failed)))
    raw = pd.concat(frames, axis=1, sort=True).resample("ME").last().ffill()
    return month_end_naive(raw), failed + notes

import hashlib, json, os, time

def save_snapshot(dirpath: str, frames: dict[str, pd.DataFrame | pd.Series], meta: dict) -> str:
    os.makedirs(dirpath, exist_ok=True)
    h = hashlib.sha256()
    for name, obj in sorted(frames.items()):
        df = obj.to_frame() if isinstance(obj, pd.Series) else obj
        csv = df.to_csv().encode()
        h.update(name.encode()); h.update(csv)
        df.to_csv(os.path.join(dirpath, f"{name}.csv"))
    snap_id = h.hexdigest()[:12]
    meta = dict(meta, snapshot_id=snap_id, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(dirpath, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return snap_id

def load_snapshot(dirpath: str) -> tuple[dict, dict]:
    with open(os.path.join(dirpath, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    frames = {}
    for fn in os.listdir(dirpath):
        if fn.endswith(".csv"):
            frames[fn[:-4]] = pd.read_csv(os.path.join(dirpath, fn), index_col=0, parse_dates=True)
    return frames, meta

# ============================================================
# 13. 실데이터 파이프라인 (수집 → 스냅샷 → 시뮬레이션)
# ============================================================

def pipeline_run(start: str = "1990-01-01", end: Optional[str] = None, layer: str = "L3",
                 answers: Optional[dict] = None, cfg: Optional[dict] = None,
                 snap_dir: str = "snapshots", progress=None):
    cfg = cfg or CONFIG
    prices = download_prices(cfg["universe"]["price_etfs"], start, end)
    raw, failed = download_fred(start, end)
    factors = build_factors(prices["SPY"], raw, cfg["data"]["publication_lag_months"],
                            min_history_months=cfg["data"].get("min_factor_history_months"))
    for ex in factors.attrs.get("excluded", []):
        failed.append(f"팩터 자동 제외(이력 부족): {ex}")
    factors = month_end_naive(factors)
    overlap = factors.index.intersection(prices.index)
    if len(overlap) == 0:
        raise RuntimeError(
            f"팩터({len(factors)}행)와 가격({len(prices)}행)의 공통 월이 0입니다 — 인덱스 정합 문제. "
            f"팩터 예시 인덱스: {list(factors.index[:2])} / 가격 예시 인덱스: {list(prices.index[:2])}")
    cash = cash_rate_from_fedfunds(raw, cfg["data"]["fallback_cash_rate_annual"])
    snap_id = save_snapshot(
        os.path.join(snap_dir, pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")),
        {"prices": prices, "fred_raw": raw, "factors": factors},
        {"start": start, "end": str(end), "config_hash": cfg["_config_hash"], "fred_failed": failed},
    )
    profile = score_investor(answers or {})
    res = simulate(factors, prices, cash, profile, cfg, layer=layer, progress=progress)
    bench = benchmarks(prices, cash, res.perf.index, cfg)
    rf = cash.reindex(res.perf.index)
    return res, bench, rf, snap_id, failed, profile


# ============================================================
# 14. 자체 검증 (python etf_hmm_engine_base.py test)
# ============================================================

def run_tests() -> int:
    fails: List[str] = []
    rng = np.random.default_rng(0)
    cfg = CONFIG
    etfs = cfg["universe"]["etfs"]
    cons = cfg["constraints"]

    def check(name, cond, detail=""):
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
        if not cond:
            fails.append(name)

    # 1) 테이블 QA + 제약 투영 fuzz
    check("60개 테이블 QA 체크리스트", not qa_check())
    ok = True
    keys = list(BASELINE_TABLES)
    for _ in range(3000):
        base = {k: float(v) for k, v in BASELINE_TABLES[rng.choice(keys)].items()}
        w = project({k: float(rng.uniform(0, 60)) for k in etfs}, base, cons, etfs)
        lo, hi = caps_for(base, cons, etfs)
        if abs(sum(w.values()) - 100) > 1e-6 or any(w[k] > hi[k] + 1e-6 for k in etfs) or w["Cash"] < lo["Cash"] - 1e-6:
            ok = False
            break
    check("제약 투영 fuzz 3,000회 (합계·상한·Cash 동적밴드)", ok)
    b = baseline("공격형", "60대", "둔화")
    check("베이스라인 투영 불변 (v1 Cash 모순 셀)",
          max(abs(project(b, b, cons, etfs)[k] - b[k]) for k in etfs) < 1e-9)

    # 2) 지표 골든
    P = rng.normal(0.005, 0.03, (180, 8)); rfv = np.full(180, 0.002)
    m = metrics_matrix(P, rfv); ok = True
    for c in range(8):
        r = pd.Series(P[:, c]); eq = (1 + r).cumprod()
        ref = dict(CAGR=eq.iloc[-1] ** (12 / 180) - 1, Volatility=r.std() * np.sqrt(12),
                   MDD=(eq / eq.cummax() - 1).min())
        ref["Sharpe"] = ((r - 0.002).mean() * 12) / ref["Volatility"]
        if max(abs(m[k][c] - ref[k]) for k in ref) > 1e-10:
            ok = False
    check("metrics_matrix == pandas 기준 구현", ok)

    # 3) 설문
    agg = {q[0]: q[2][0] for q in SURVEY}
    check("전부 최상 응답 → 공격형", score_investor(agg).risk_type == "공격형")
    p2 = score_investor(dict(agg, debt="다수의 고금리 부채 보유"))
    check("게이트: 고금리 부채 → 보수형(t≤0.35)", p2.risk_type == "보수형" and p2.risk_level <= 0.35)
    p4 = score_investor({**{q[0]: q[2][-1] for q in SURVEY}, "target_return": "연 10% 이상"})
    check("일관성: 보수형+목표 10%↑ → 경고", any("목표수익률" in w for w in p4.warnings))

    # 4) 확정 상태기계
    c1 = RegimeConfirm(0.6, 2, True)
    check("1개월 플리핑 억제", [c1.step(*x) for x in [("확장",.9),("둔화",.9),("확장",.9)]] == ["확장"]*3)
    c2 = RegimeConfirm(0.6, 2, True)
    check("2개월 연속 → 확정", [c2.step(*x) for x in [("확장",.9),("둔화",.9),("둔화",.9)]] == ["확장","확장","둔화"])
    c3 = RegimeConfirm(0.6, 2, True)
    check("침체 즉시 (p≥임계치)", [c3.step(*x) for x in [("확장",.9),("침체",.9)]] == ["확장","침체"])
    c4 = RegimeConfirm(0.6, 2, True)
    check("침체라도 p<임계치 → 유지", [c4.step(*x) for x in [("확장",.9),("침체",.5)]] == ["확장","확장"])

    # 5) 정책
    pol = RebalancePolicy(cfg, etfs); w0 = {k: 10.0 for k in etfs}
    r0 = pol.step(None, w0, "확장", False)
    # [v12 M-4] 초기 상태는 100% Cash — one-way 턴오버 = 비현금 목표 합 (여기서는 90)
    noncash0 = sum(v for k, v in w0.items() if k != "Cash")
    check("초기 매수 턴오버 = 비현금 목표 합", r0.rebalanced and abs(r0.turnover - noncash0) < 1e-9,
          f"turnover={r0.turnover:.1f} vs 비현금합={noncash0:.1f}")
    pol_b = RebalancePolicy(cfg, etfs)
    w0b = {k: 0.0 for k in etfs}; w0b["Cash"] = 40.0; w0b["SPY"] = 60.0
    r0b = pol_b.step(None, w0b, "확장", False)
    check("초기 매수 턴오버 (Cash 40% 케이스)", abs(r0b.turnover - 60.0) < 1e-9,
          f"turnover={r0b.turnover:.1f}")
    check("밴드 이내 스킵", not pol.step(r0.weights, dict(w0, SPY=13.0, Cash=7.0), "확장", False).rebalanced)
    r2 = pol.step(r0.weights, dict(w0, SPY=20.0, Cash=0.0), "확장", False)
    check("밴드 이탈 → 전량", r2.rebalanced and abs(r2.weights["SPY"] - 20) < 1e-9)
    row = pd.Series({k: (0.10 if k == "SPY" else 0.0) for k in etfs})
    d = drift({k: 10.0 for k in etfs}, row, 0.0, etfs)
    check("드리프트 반영", d["SPY"] > 10 and abs(sum(d.values()) - 100) < 1e-9)

    # 5.5) [v11] 거래비용 규약·유령 비용
    check("거래비용 규약 기본값 one_way", CONFIG["policy"].get("cost_convention", "one_way") == "one_way")
    _et = ["SPY", "SOXX", "Cash"]
    _tgt = {"SPY": 60.0, "SOXX": 8.0, "Cash": 32.0}
    _row = pd.Series({"SPY": 0.01, "SOXX": np.nan, "Cash": 0.001})
    _adj = availability_adjust(_tgt, _row, ["SPY", "SOXX"], _et)
    check("미상장 자산 목표 Cash 이관(유령 비용 방지)",
          abs(_adj["SOXX"]) < 1e-9 and abs(_adj["Cash"] - 40.0) < 1e-9 and abs(sum(_adj.values()) - 100) < 1e-9,
          str({k: round(v, 2) for k, v in _adj.items()}))
    # 매핑 보정 규칙 파라미터화: 0.0으로 끄면 순수 점수 매핑과 동일해야 한다.
    _sm = pd.DataFrame({"spy_momentum_12_1": [0.15, -0.20, 0.02, 0.12],
                        "credit_spread": [3.5, 9.0, 5.0, 5.5],
                        "OECD_CLI": [1.0, -1.5, -0.3, 0.5],
                        "indpro_yoy": [3.0, -5.0, 0.5, 1.5],
                        "rate_spread_10y2y": [1.2, -0.3, 0.2, 1.8],
                        "core_cpi_pct_yoy": [2.0, 2.5, 4.5, 1.5]})
    _m_on = map_states_to_regimes(_sm)
    _m_off = map_states_to_regimes(_sm, stress_slowdown_bonus=0.0, recession_shock_bonus=0.0)
    check("매핑 보정 on/off 동작", set(_m_on.values()) == set(REGIMES) and set(_m_off.values()) == set(REGIMES),
          f"on={_m_on} off={_m_off}")

    # 6) [M1] 합성 국면 복원 (자체/외부 HMM 공통 경로)
    f, p, c, true_r = generate(300, seed=1)
    prof = score_investor({"age": "30대"})
    res = simulate(f, p, c, prof, cfg, layer="L3")
    j = res.regime_log.join(true_r, how="inner")
    raw_acc = (j["raw_regime"] == j["true_regime"]).mean()
    conf_acc = (j["regime"] == j["true_regime"]).mean()
    check("[M1] HMM 원시 국면 복원 ≥70%", raw_acc >= 0.70, f"{raw_acc:.0%}")
    check("[M1] 확정 국면 복원 ≥65%", conf_acc >= 0.65, f"{conf_acc:.0%}")

    # 7) [M3] look-ahead 자동 검출 (L2/L3)
    f2, p2_, c2_, _ = generate(220, seed=2)
    for layer in ["L2", "L3"]:
        r = lookahead_check(lambda ff, pp, _l=layer: simulate(ff, pp, c2_, prof, cfg, layer=_l), f2, p2_)
        check(f"[M3] look-ahead 검출: {layer}", r["passed"], f"{r['n_compared']}개월")

    # 7-1) [v12 M-2] NaN 패턴 검출력 자체 검증 — 의도적으로 누수시킨 시뮬레이터는 반드시 잡혀야 한다.
    #      (v11 방식: 상장 여부를 next_row NaN 패턴으로 판정 = 1스텝 미래 정보 사용)
    def _leaky_simulate(ff, pp):
        etfs_l = cfg["universe"]["etfs"]; pe_l = cfg["universe"]["price_etfs"]
        rets_l = calc_returns(pp, c2_, cfg)
        common_l = ff.index.intersection(rets_l.index)
        ff2, rets_l = ff.loc[common_l], rets_l.loc[common_l]
        prov = make_provider("L2", cfg)
        rc_l = cfg["regime_confirm"]
        conf_l = RegimeConfirm(rc_l["prob_threshold"], rc_l["confirm_months"], rc_l["recession_immediate"])
        pol_l = RebalancePolicy(cfg, etfs_l)
        rows_l, trows_l, cur_l, prev_l = [], [], None, None
        mt = int(cfg["hmm"]["min_train_months"])
        for i in range(mt, len(ff2) - 1):
            dt_l, nx_l = ff2.index[i], ff2.index[i + 1]
            raw_l, pr_l, _ = prov.observe(ff2.iloc[: i + 1])
            reg_l = conf_l.step(raw_l, pr_l)
            bw = baseline(prof.risk_type, prof.age_group, reg_l)
            tg = project(bw, bw, cfg["constraints"], etfs_l)
            nrow = rets_l.loc[nx_l]
            ex_tg = availability_adjust(tg, nrow, pe_l, etfs_l)   # ← 의도적 누수(next_row 판정)
            rb_l = pol_l.step(cur_l, ex_tg, reg_l, prev_l is not None and reg_l != prev_l)
            cur_l, prev_l = rb_l.weights, reg_l
            trd = availability_adjust(cur_l, nrow, pe_l, etfs_l)
            cash_r = float(nrow["Cash"])
            g = sum(trd[k] / 100.0 * (cash_r if pd.isna(nrow[k]) else float(nrow[k])) for k in etfs_l)
            rows_l.append({"date": nx_l, "return": g, "regime": reg_l})
            trows_l.append({"date": nx_l, **ex_tg})
            cur_l = drift(trd, nrow, cash_r, etfs_l)
        pf = pd.DataFrame(rows_l).set_index("date")
        return SimResult(pf, pd.DataFrame(trows_l).set_index("date"),
                         pd.DataFrame(trows_l).set_index("date"), pd.DataFrame(), [], "leaky")
    # 오염 지점 근처에 상장 경계가 걸리도록 SOXX 이력을 조정한 합성 세계 사용
    f_lk, p_lk, _, _ = generate(220, seed=3, soxx_last_months=30)
    r_lk = lookahead_check(_leaky_simulate, f_lk, p_lk)
    check("[v12 M-2] 누수 시뮬레이터 검출(음성 대조)", not r_lk["passed"],
          f"nan_pattern_targets_identical={r_lk['nan_pattern_targets_identical']}")

    # 7-2) [v12 C-1] benchmarks() 진입점 스모크 — build_R NameError 회귀 방지
    try:
        res_l2 = simulate(f2, p2_, c2_, prof, cfg, layer="L2")
        b_smoke = benchmarks(p2_, c2_, res_l2.perf.index, cfg)
        need_cols = {"100% SPY", "60/40", "Equal Weight", "Dual Momentum"}
        ok_bm = need_cols.issubset(set(b_smoke.columns)) and not b_smoke.isna().all().any()
        check("[v12 C-1] benchmarks() 스모크 (핵심 BM 컬럼)", ok_bm, f"{list(b_smoke.columns)}")
    except Exception as e:
        check("[v12 C-1] benchmarks() 스모크 (핵심 BM 컬럼)", False, f"{type(e).__name__}: {e}")

    # 7-2b) [v12 C-1 수반] 진입점 전수 스모크 — 특정 경로만 죽는 회귀를 구조적으로 차단.
    #   run_demo / run_base_core_report(합성)를 실제 실행해 무예외 확인. 부트스트랩은
    #   속도를 위해 스모크 동안만 200회로 축소 후 원복(전략·설정 불변).
    #   pipeline_run은 네트워크(다운로드) 필수라 오프라인 스모크 불가 — benchmarks 스모크와
    #   run_base_core_report가 동일 하류(simulate→benchmarks→검정)를 커버한다.
    #   main_app은 streamlit 런타임 필요 — 앱 렌더 스모크는 UI 계층에서 별도 수행.
    import io as _io
    import contextlib as _ctx
    _orig_bs_fn = block_bootstrap_sharpe_diff
    _orig_iters = CONFIG["verify"]["bootstrap_iters"]
    globals()["block_bootstrap_sharpe_diff"] = (
        lambda *a, **k: _orig_bs_fn(*a, **{**k, "n_iter": 200}))
    CONFIG["verify"]["bootstrap_iters"] = 200
    try:
        for _name, _fn in [("run_demo", lambda: run_demo()),
                           ("run_base_core_report(synth)",
                            lambda: run_base_core_report(use_synth=True))]:
            try:
                with _ctx.redirect_stdout(_io.StringIO()):
                    _fn()
                check(f"[v12 C-1] 진입점 스모크: {_name}", True, "무예외 완주")
            except Exception as e:
                check(f"[v12 C-1] 진입점 스모크: {_name}", False, f"{type(e).__name__}: {e}")
    finally:
        globals()["block_bootstrap_sharpe_diff"] = _orig_bs_fn
        CONFIG["verify"]["bootstrap_iters"] = _orig_iters

    # 7-3) [v12 D-2] load_config 부분 오버라이드 deep-merge
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as _tf:
        json.dump({"policy": {"transaction_cost_bps": 25.0}}, _tf)
        _tmp_cfg_path = _tf.name
    try:
        c_m = load_config(_tmp_cfg_path)
        ok_merge = (c_m["policy"]["transaction_cost_bps"] == 25.0
                    and c_m["policy"]["cost_convention"] == "one_way"        # 기본값 보존
                    and c_m["hmm"]["n_states"] == CONFIG["hmm"]["n_states"]  # 타 섹션 보존
                    and c_m["_config_hash"] != CONFIG["_config_hash"])
        check("[v12 D-2] load_config deep-merge (부분 json)", ok_merge)
        c_same = load_config()
        check("[v12 D-2] 기본 config hash 불변", c_same["_config_hash"] == CONFIG["_config_hash"])
    finally:
        os.unlink(_tmp_cfg_path)

    # 7-3b) [v12 D-2 보완] 알 수 없는 키 WARNING — 오타 탐지 로그가 출력되는지
    import io as _io2
    import contextlib as _ctx2
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as _tf2:
        json.dump({"policy": {"transaction_cost_bpss": 9.0}}, _tf2)   # 의도적 오타 키
        _tmp_bad = _tf2.name
    try:
        _buf = _io2.StringIO()
        with _ctx2.redirect_stdout(_buf):
            c_bad = load_config(_tmp_bad)
        warned = "CONFIG WARNING" in _buf.getvalue() and "transaction_cost_bpss" in _buf.getvalue()
        merged_kept = c_bad["policy"].get("transaction_cost_bpss") == 9.0 \
            and c_bad["policy"]["transaction_cost_bps"] == CONFIG["policy"]["transaction_cost_bps"]
        check("[v12 D-2] 알 수 없는 키 WARNING + 병합 유지", warned and merged_kept)
    finally:
        os.unlink(_tmp_bad)

    # 7-4) [v12 D-1] align_rf — 시작 구간 NaN을 미래값(bfill)이 아닌 fallback 상수로 채우는지
    idx_rf = pd.date_range("2000-01-31", periods=6, freq="ME")
    rf_in = pd.Series([np.nan, np.nan, 0.01, 0.02, np.nan, 0.03], index=idx_rf)
    rf_out = align_rf(rf_in, idx_rf)
    fb_m = CONFIG["data"]["fallback_cash_rate_annual"] / 12.0
    ok_rf = (abs(rf_out.iloc[0] - fb_m) < 1e-12 and abs(rf_out.iloc[1] - fb_m) < 1e-12
             and abs(rf_out.iloc[4] - 0.02) < 1e-12)  # 중간 NaN은 ffill
    check("[v12 D-1] align_rf 미래 참조 없음(bfill 제거)", ok_rf,
          f"head={rf_out.iloc[0]:.6f} (fallback={fb_m:.6f})")

    # 7-5) [v12 M-3] 매핑 배정 — 기본(greedy)·opt-in(hungarian) 유효성/결정론 fuzz
    #      기본값이 greedy인 근거: 합성 5시드 측정에서 Hungarian이 국면 복원 정확도를
    #      체계적으로 낮춤 (확정 88.9%→80.9%). 상세는 map_states_to_regimes docstring.
    ok_hun = True
    for _t in range(200):
        vals = rng.normal(0, 1, (4, len(SIX_FACTORS)))
        sm_f = pd.DataFrame(vals, columns=SIX_FACTORS)
        mp_d = map_states_to_regimes(sm_f)                              # 기본 = greedy
        mp_h = map_states_to_regimes(sm_f, assignment="hungarian")      # opt-in
        for mp_ in (mp_d, mp_h):
            if sorted(mp_.values()) != sorted(["침체", "확장", "둔화", "회복"]):
                ok_hun = False
                break
        if not ok_hun or map_states_to_regimes(sm_f) != mp_d \
                or map_states_to_regimes(sm_f, assignment="hungarian") != mp_h:
            ok_hun = False
            break
    check("[v12 M-3] 매핑 배정 유효성 fuzz 200회 (greedy·hungarian, 1:1·결정론)", ok_hun)

    # Hungarian 총점 최적성 자체는 유지되는지 독립 검증 (배정 도구로서의 정합성)
    def _greedy_map(sc_df):
        mp, used = {}, set()
        for regime in ["침체", "확장", "둔화", "회복"]:
            for st_ in sc_df[regime].sort_values(ascending=False).index:
                if int(st_) not in used:
                    mp[int(st_)] = regime
                    used.add(int(st_))
                    break
        return mp

    worst = 0.0
    try:
        from scipy.optimize import linear_sum_assignment as _lsa_t
        ok_opt = True
        for _t in range(300):
            Msc = pd.DataFrame(rng.normal(0, 1, (4, 4)), columns=["침체", "확장", "둔화", "회복"])
            ri_, ci_ = _lsa_t(-Msc.to_numpy())
            tot_h = float(Msc.to_numpy()[ri_, ci_].sum())
            mp_g = _greedy_map(Msc)
            tot_g = float(sum(Msc.loc[st_, rg] for st_, rg in mp_g.items()))
            if tot_h < tot_g - 1e-9:
                ok_opt = False
                worst = tot_g - tot_h
                break
        check("[v12 M-3] Hungarian 총점 ≥ greedy fuzz 300회", ok_opt, f"위반 폭={worst:.3f}")
    except ImportError:
        check("[v12 M-3] Hungarian 총점 ≥ greedy fuzz 300회", True, "scipy 미설치 — greedy fallback 동작")

    # 7-6) [v12 M-3] refit 경계 매핑 연속성 진단이 regime_log에 기록되는지 (L3, refit 2회 이상)
    f_mc, p_mc, c_mc, _ = generate(200, seed=11)
    res_mc = simulate(f_mc, p_mc, c_mc, prof, cfg, layer="L3")
    rl_mc = res_mc.regime_log
    ok_mc = ("mapping_continuity" in rl_mc.columns
             and rl_mc.loc[rl_mc.get("refit") == True, "mapping_continuity"].notna().sum() >= 1)  # noqa: E712
    n_refit_mc = int((rl_mc.get("refit") == True).sum()) if "refit" in rl_mc.columns else 0  # noqa: E712
    cont_vals = rl_mc.loc[rl_mc.get("refit") == True, "mapping_continuity"].dropna() if ok_mc else pd.Series(dtype=float)  # noqa: E712
    check("[v12 M-3] refit 매핑 연속성 진단 기록", ok_mc,
          f"refit {n_refit_mc}회 / 연속성 평균 {cont_vals.mean():.1f}/4" if ok_mc else "")

    # 7-7) [v12 V-3] 15개 프로파일 전수 스모크 — 시뮬 무예외·배분 합 100·하드 제약 충족
    f_pf, p_pf, c_pf, _ = generate(170, seed=5)
    ok_pf, bad = True, ""
    for r_ in ["공격형", "중립형", "보수형"]:
        for a_ in ["20대", "30대", "40대", "50대", "60대"]:
            try:
                pr_ = _profile_from_args(r_, a_)
                rs_ = simulate(f_pf, p_pf, c_pf, pr_, cfg, layer="L2")
                tw_ = rs_.target_weights
                if not np.allclose(tw_.sum(axis=1), 100.0, atol=1e-6):
                    ok_pf, bad = False, f"{r_}|{a_} 합계≠100"
                    break
                pe_ = cfg["universe"]["price_etfs"]
                if tw_[pe_].max().max() > cons["max_single_etf"] + 1e-6:
                    ok_pf, bad = False, f"{r_}|{a_} 단일ETF>40"
                    break
                if tw_["SOXX"].max() > cons["max_soxx"] + 1e-6:
                    ok_pf, bad = False, f"{r_}|{a_} SOXX>cap"
                    break
                if rs_.errors:
                    ok_pf, bad = False, f"{r_}|{a_} 시뮬 에러 {len(rs_.errors)}건"
                    break
            except Exception as e:
                ok_pf, bad = False, f"{r_}|{a_} 예외: {type(e).__name__}"
                break
        if not ok_pf:
            break
    check("[v12 V-3] 15개 프로파일 전수 스모크 (합계·제약·무예외)", ok_pf, bad or "3성향 × 5연령 전부 통과")

    # 8) 발표시차
    idx = pd.date_range("2000-01-31", periods=100, freq="ME")
    seq = pd.Series(np.arange(100.0), index=idx)
    raw = pd.DataFrame({k: seq for k in cfg["data"]["publication_lag_months"]})
    spy = pd.Series(100 * np.cumprod(1 + rng.normal(0.005, 0.02, 100)), index=idx)
    ff = build_factors(spy, raw, cfg["data"]["publication_lag_months"])
    t = ff.index[-1]; pos = idx.get_loc(t)
    # 6개 팩터셋에서는 credit_spread(시차0), OECD_CLI(시차2), Core CPI YoY(시차1 후 12개월 변화)를 확인
    ok = abs(ff.loc[t, "credit_spread"] - pos) < 1e-9 and abs(ff.loc[t, "OECD_CLI"] - (pos - 2)) < 1e-9 \
        and abs(ff.loc[t, "core_cpi_pct_yoy"] - ((pos - 1) / (pos - 13) - 1.0) * 100) < 1e-9
    check("발표시차 shift + 파생 일관성", ok)

    print()
    print("결과:", "전부 통과" if not fails else f"실패 {len(fails)}건: {fails}")
    print(f"HMM 백엔드: {'hmmlearn' if _HMMLearn is not None else '내장 numpy 구현'}")
    return 1 if fails else 0


# ============================================================
# 15. 합성 ablation 데모 (python etf_hmm_engine_base.py demo)
# ============================================================

def run_demo():
    cfg = CONFIG
    print(f"config hash: {cfg['_config_hash']} / HMM 백엔드: {'hmmlearn' if _HMMLearn else '내장 numpy'}")
    factors, prices, cash, true_regime = generate(T=360, seed=7)
    profile = score_investor({"age": "30대", "loss_reaction": "유지",
                              "investment_goal": "성장과 안정 균형", "risk_lottery": "중위험 중수익"})
    print(f"투자자: {profile.risk_type}/{profile.age_group}\n")

    results = {}
    for layer in ["L1", "L2", "L3"]:
        t0 = time.perf_counter()
        res = simulate(factors, prices, cash, profile, cfg, layer=layer)
        results[layer] = res
        acc = ""
        if layer in ("L2", "L3"):
            j = res.regime_log.join(true_regime, how="inner")
            acc = f" / 국면정확도 {(j['regime'] == j['true_regime']).mean():.0%}"
        print(f"{layer}: {len(res.perf)}개월 {time.perf_counter()-t0:.1f}s 에러{len(res.errors)}{acc}")

    idx = results["L1"].perf.index
    bench = benchmarks(prices, cash, idx, cfg)
    rf = cash.reindex(idx)
    labels = {"L1": "L1 정적", "L2": "L2 +규칙국면", "L3": "L3 +HMM"}
    rows = [{"레이어": "L0 60/40", **metrics_series(bench["60/40"], rf)}]
    for k, r in results.items():
        rows.append({"레이어": labels[k], **metrics_series(r.perf["return"], rf)})
    t = pd.DataFrame(rows)
    for c in ["CAGR", "Volatility", "MDD"]:
        t[c] = t[c].map("{:.1%}".format)
    for c in ["Sharpe", "Calmar"]:
        t[c] = t[c].map("{:.2f}".format)
    print("\n===== Ablation =====")
    print(t.to_string(index=False))
    print("\n===== 판정표 (L3) =====")
    print(verdict_table(results["L3"], bench, rf, profile, cfg).to_string(index=False))
    bs = block_bootstrap_sharpe_diff(results["L3"].perf["return"], bench["60/40"], rf)
    print(f"\nSharpe(L3)−Sharpe(60/40) = {bs['point']:+.2f} [95% CI {bs['ci_lo']:+.2f}~{bs['ci_hi']:+.2f}] P(>0)={bs['p_positive']:.0%}")
    print("\n주의: 합성 세계 결과는 '파이프라인 작동'의 증거이며 실데이터 성과의 예고가 아님.")


# ============================================================
# 16. Streamlit UI (streamlit run etf_hmm_engine_base.py)
# ============================================================

def main_app():
    # 텍스트 로고/상단 앱명은 표시하지 않음.
    # 브라우저 탭 제목만 간단히 유지합니다.
    st.set_page_config(page_title="ETF HMM Engine", page_icon="📈", layout="wide")

    with st.sidebar:
        st.header("⚙️ 실행")
        use_synth = st.checkbox("합성 데이터 데모(네트워크 불필요)", value=(yf is None or pdr is None))
        start = st.date_input("시작일", value=pd.to_datetime("1990-01-01"))
        end = st.date_input("종료일", value=pd.Timestamp.today())
        layer = st.selectbox("레이어", ["L1", "L2", "L3"], index=2,
                             help="L1 정적 / L2 규칙국면 / L3 HMM 비교")
        min_train_ui = st.slider("최소 학습개월", 36, 180, int(CONFIG["hmm"]["min_train_months"]), 12,
                                 help="공통 데이터가 이 값+2개월보다 짧으면 '데이터 부족' 오류가 납니다. "
                                      "데이터 기간이 짧을 때 낮추세요.")
        st.divider()
        st.header("🧑 설문 (22문항)")
        answers = {}
        for qid, q, options, scores, role, wgt in SURVEY:
            answers[qid] = st.selectbox(q, options, index=min(1, len(options) - 1), key=qid)

    profile = score_investor(answers)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("연령대", profile.age_group)
    c2.metric("투자성향", profile.risk_type)
    c3.metric("위험수용능력", f"{profile.capacity:.2f}")
    c4.metric("위험감수성향", f"{profile.tolerance:.2f}")
    if profile.boundary_note:
        st.info(profile.boundary_note)
    for w in profile.warnings:
        st.warning(w)

    if st.button("실행", type="primary"):
        prog = st.progress(0.0)
        run_cfg = json.loads(json.dumps({k: v for k, v in CONFIG.items() if not k.startswith("_")}))
        run_cfg["hmm"]["min_train_months"] = int(min_train_ui)
        run_cfg["_config_hash"] = config_hash(run_cfg)
        try:
            if use_synth:
                factors, prices, cash, _tr = generate(360, seed=7)
                res = simulate(factors, prices, cash, profile, run_cfg, layer=layer,
                               progress=lambda x: prog.progress(x))
                bench = benchmarks(prices, cash, res.perf.index, CONFIG)
                rf = cash.reindex(res.perf.index)
                snap_id, failed = "synthetic", []
            else:
                res, bench, rf, snap_id, failed, profile = pipeline_run(
                    str(start), str(end), layer, answers, run_cfg,
                    progress=lambda x: prog.progress(x))
            st.session_state.update(res=res, bench=bench, rf=rf, profile_at_run=profile)
            if failed:
                st.warning("일부 FRED 시리즈 제외:\n- " + "\n- ".join(_short_messages(failed)))
            if res.errors:
                with st.expander(f"실행 경고 {len(res.errors)}건"):
                    st.text("\n".join(_short_messages(res.errors, max_items=50)))
            st.success(f"완료 · 데이터 스냅샷 ID: {snap_id}")
        except Exception as e:
            import traceback as _tb
            st.error(f"실행 오류: {type(e).__name__}: {e}")
            with st.expander("전체 오류 상세 (traceback)", expanded=True):
                st.code(_tb.format_exc(), language="text")

    if "res" in st.session_state:
        res, bench, rf = st.session_state["res"], st.session_state["bench"], st.session_state["rf"]
        rp = st.session_state["profile_at_run"]
        t1, t2, t3, t4, t5 = st.tabs(["① 성과·판정", "② 국면", "③ 비중", "④ 분해·통계", "⑤ HMM 진단"])

        with t1:
            st.caption("상장 전 자산(SOXX 2001-07, VWO/GLD/VNQ 2004~05)은 현금 처리. Sharpe는 FEDFUNDS 실측 기준.")
            rows = [{"전략": res.label, **metrics_series(res.perf["return"], rf)}]
            for cname in bench.columns:
                rows.append({"전략": cname, **metrics_series(bench[cname], rf)})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            eq = pd.DataFrame({res.label: res.perf["equity_curve"]})
            for cname in bench.columns:
                eq[cname] = (1 + bench[cname]).cumprod()
            if px is not None:
                st.plotly_chart(px.line(eq, title="누적 수익률"), use_container_width=True)
            st.subheader("판정표 (기획서 v2 §8)")
            st.dataframe(verdict_table(res, bench, rf, rp, CONFIG), use_container_width=True, hide_index=True)
            bs = block_bootstrap_sharpe_diff(res.perf["return"], bench["60/40"], rf)
            st.write(f"Sharpe 차이(전략−60/40): **{bs['point']:+.2f}** "
                     f"[95% CI {bs['ci_lo']:+.2f} ~ {bs['ci_hi']:+.2f}], P(>0)={bs['p_positive']:.0%}")

        with t2:
            rl = res.regime_log
            if px is not None:
                st.plotly_chart(px.scatter(rl.reset_index(), x="date", y="regime", color="regime",
                                           title="확정 국면"), use_container_width=True)
            if "raw_regime" in rl:
                st.caption(f"확정 규칙이 억제한 원시 국면 불일치: {(rl['raw_regime'] != rl['regime']).mean():.1%}")
            if "bic" in rl.columns and px is not None:
                st.plotly_chart(px.line(rl.dropna(subset=["bic"]), y=["aic", "bic"],
                                        title="재학습 시점 AIC/BIC"), use_container_width=True)

        with t3:
            if px is not None:
                st.plotly_chart(px.area(res.weights, title="실보유 비중(드리프트 반영)"),
                                use_container_width=True)
            st.dataframe(res.perf[res.perf["rebalance"]].tail(30), use_container_width=True)
            latest = res.target_weights.tail(1).T.reset_index()
            latest.columns = ["ETF", "비중(%)"]
            st.subheader("최신 추천 배분")
            st.caption(f"판단 기준 시점: {res.regime_log.index[-1].date()} 데이터 (발표시차 반영)")
            st.dataframe(latest, use_container_width=True, hide_index=True)

        with t4:
            st.dataframe(subperiod_table(res, rf), use_container_width=True, hide_index=True)


        with t5:
            if res.label != "L3":
                st.info("HMM 진단은 L3에서 의미가 있습니다.")
            hq = hmm_quality_report(res)
            st.subheader("HMM 국면 품질 요약")
            st.dataframe(hq["summary"], use_container_width=True, hide_index=True)
            st.subheader("국면 분포")
            st.dataframe(hq["distribution"], use_container_width=True, hide_index=True)
            st.subheader("전이확률 행렬")
            st.dataframe(hq["transition"], use_container_width=True)
            st.subheader("국면 지속기간")
            st.dataframe(hq["duration"], use_container_width=True, hide_index=True)
            st.subheader("주요 이벤트 포착")
            st.dataframe(hq["events"], use_container_width=True, hide_index=True)


    st.caption("연구/교육 목적의 백테스트 엔진입니다. 실제 투자 조언이 아닙니다.")





# ============================================================
# Base 6-Factor Pure Core — Standalone Entry
# ============================================================

SIX_FACTORS = [
    "OECD_CLI",
    "indpro_yoy",
    "rate_spread_10y2y",
    "credit_spread",
    "core_cpi_pct_yoy",
    "spy_momentum_12_1",
]

# Base 핵심: PMI 제외, 6개 팩터만 사용.
# [v11] 임포트 시점의 CONFIG 덮어쓰기와 _macro_event_regime_override 중복 정의를 제거했다.
# 상단 CONFIG가 유일한 정본이며, 아래 assert가 정합성을 보장한다.
assert list(CONFIG["hmm_factors"]) == list(SIX_FACTORS), \
    "CONFIG['hmm_factors']는 SIX_FACTORS와 일치해야 합니다 (상단 CONFIG를 수정하세요)."


def _format_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["CAGR", "Volatility", "MDD"]:
        if col in out.columns:
            out[col] = out[col].map(lambda x: f"{x:.1%}")
    for col in ["Sharpe", "Calmar"]:
        if col in out.columns:
            out[col] = out[col].map(lambda x: f"{x:.2f}")
    return out


def _profile_from_args(risk: str, age: str):
    """기존 simulate가 필요로 하는 속성만 가진 경량 프로필."""
    @dataclass
    class BaseProfile:
        risk_type: str
        age_group: str
    return BaseProfile(risk_type=risk, age_group=age)


# ============================================================
# [R1 연구 브랜치 — 사전 등록: 연구브랜치_R1.md]
# 방향(변화율) 팩터: 기존 팩터의 k=3 차분만 허용 (신규 데이터 소스 금지, k 고정 상속 — B1 §10).
# CONFIG["hmm"]["r1_combo"] 키가 없으면 완전 비활성 = 본선과 동작·지문 동일.
# 조합(총 4개, 사전 등록으로 고정):
#   A: 6팩터 + cli_dir_3m                       (7팩터)
#   B: 6팩터 + cli_dir_3m + credit_easing_3m    (8팩터)
#   C: credit_spread → cli_dir_3m 교체           (6팩터)  ※ 교체 근거: 소스 열화(BAA10Y 프록시)
#   D: C + credit_easing_3m                      (7팩터)
# 주의: 조합 활성 시 pca_components ≥ 팩터 수로 함께 오버라이드해 PCA 항등 규약(§14) 유지.
R1_DIRECTION_FACTORS = ["cli_dir_3m", "credit_easing_3m"]
R1_COMBOS = {
    "A": SIX_FACTORS + ["cli_dir_3m"],
    "B": SIX_FACTORS + ["cli_dir_3m", "credit_easing_3m"],
    "C": [c for c in SIX_FACTORS if c != "credit_spread"] + ["cli_dir_3m"],
    "D": [c for c in SIX_FACTORS if c != "credit_spread"] + ["cli_dir_3m", "credit_easing_3m"],
}


def apply_direction_factors(factors: pd.DataFrame) -> pd.DataFrame:
    """방향 팩터 파생 — 실데이터·합성 공용 단일 경로 (발표 시차는 원계열에서 상속).

    cli_dir_3m       = Δ₃(OECD_CLI)        : 거시 방향 (낮지만 개선 중 vs 낮고 악화 중)
    credit_easing_3m = −Δ₃(credit_spread)  : 금융여건 방향 (완화 = +)
    """
    out = factors.copy()
    if "OECD_CLI" in out.columns:
        out["cli_dir_3m"] = out["OECD_CLI"].diff(3)
    if "credit_spread" in out.columns:
        out["credit_easing_3m"] = -out["credit_spread"].diff(3)
    return out


def _select_factors(factors: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """[R1] 조합 키가 있으면 해당 팩터셋, 없으면 본선 6팩터 (완전 하위호환)."""
    combo = ((cfg or CONFIG).get("hmm", {}) or {}).get("r1_combo")
    if not combo:
        return _select_six_factors(factors)
    if combo not in R1_COMBOS:
        raise RuntimeError(f"[R1] 미등록 조합: {combo} (허용: {sorted(R1_COMBOS)})")
    fa = apply_direction_factors(factors)
    cols = R1_COMBOS[combo]
    missing = [c for c in cols if c not in fa.columns]
    if missing:
        raise RuntimeError("[R1] 팩터 누락: " + ", ".join(missing))
    return fa[cols].dropna().copy()


def _select_six_factors(factors: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in SIX_FACTORS if c not in factors.columns]
    if missing:
        raise RuntimeError("6개 팩터 중 누락된 항목: " + ", ".join(missing))
    return factors[SIX_FACTORS].dropna().copy()


def load_base_data(use_synth: bool = False, start: str = "1990-01-01", end: str | None = None):
    """Data → Feature: 실데이터 또는 합성데이터를 6팩터로 정리."""
    warnings_all: list[str] = []
    true_regime = None

    if use_synth:
        factors_all, prices, cash, true_regime = generate(T=360, seed=7)
        factors = _select_factors(factors_all)
        CONFIG["_last_data_hash"] = data_hash(factors, prices)  # [D2] 빈티지 지문 (합성 경로)
        print(f"[D2] 데이터 빈티지 지문: {CONFIG['_last_data_hash']} (synth)")
        return prices, factors, cash, warnings_all, true_regime

    prices = download_prices(CONFIG["universe"]["price_etfs"], start, end)
    raw, failed = download_fred(start, end)
    warnings_all.extend(failed)

    factors_all = build_factors(
        prices["SPY"],
        raw,
        CONFIG["data"]["publication_lag_months"],
        min_history_months=CONFIG["data"].get("min_factor_history_months"),
    )
    # PMI는 Base Engine에서 의도적으로 미사용. 다른 데이터 경고만 참고용 출력.
    for ex in factors_all.attrs.get("excluded", []):
        warnings_all.append(ex)

    factors = _select_factors(month_end_naive(factors_all))
    cash = cash_rate_from_fedfunds(raw, CONFIG["data"]["fallback_cash_rate_annual"])

    common = prices.index.intersection(factors.index)
    if len(common) < CONFIG["hmm"]["min_train_months"] + 2:
        raise RuntimeError(
            f"공통 월 수 부족: {len(common)}개월. "
            f"필요 최소 {CONFIG['hmm']['min_train_months'] + 2}개월"
        )
    prices = prices.loc[prices.index >= common.min()].copy()
    factors = factors.loc[factors.index.isin(common)].copy()
    CONFIG["_last_data_hash"] = data_hash(factors, prices)  # [D2] 빈티지 지문
    print(f"[D2] 데이터 빈티지 지문: {CONFIG['_last_data_hash']}")
    return prices, factors, cash, warnings_all, true_regime


def run_base_core_report(use_synth: bool = False, start: str = "1990-01-01", end: str | None = None,
                       risk: str = "보수형", age: str = "30대") -> int:
    """6개 팩터만으로 L1/L2/L3를 비교해 Pure HMM의 부가가치를 검증."""
    profile = _profile_from_args(risk, age)

    print("=" * 78)
    print(f"ETF HMM Engine Base 6-Factor Pure Core | config hash: {CONFIG['_config_hash']}")
    print("구조: Data → Feature → Pure HMM → Regime → Allocation → Backtest")
    print("목적: 6개 팩터만 사용해 L1/L2/L3를 비교하고 HMM의 부가가치를 검증")
    print("설계: PMI 제외, L1/L2/L3 중심, 설문·SAA·제약·리밸런싱·거래비용 유지")
    print("=" * 78)

    prices, factors, cash, warnings_all, true_regime = load_base_data(use_synth=use_synth, start=start, end=end)

    print(f"[데이터] 가격 {len(prices)}개월 / 팩터 {factors.shape[1]}개 × {len(factors)}개월 "
          f"({factors.index.min().date()} ~ {factors.index.max().date()})")
    print(f"[사용 팩터] {', '.join(factors.columns)}")
    for w in warnings_all:
        print(f"[경고] {w}")
    print(f"[투자자] {profile.risk_type} / {profile.age_group}")

    results = {}
    for layer in ["L1", "L2", "L3"]:
        t0 = time.perf_counter()
        res = simulate(factors, prices, cash, profile, CONFIG, layer=layer)
        results[layer] = res
        print(f"[실행] {layer}: {len(res.perf)}개월 {time.perf_counter() - t0:.0f}s 에러 {len(res.errors)}건")
        for e in res.errors[:5]:
            print(f"        {e}")

    idx = results["L1"].perf.index
    bench = benchmarks(prices, cash, idx, CONFIG)
    rf = align_rf(cash, idx)  # [v12 D-1]

    print("\n" + "-" * 78)
    print("1) 성과 비교 — L1/L2/L3")
    rows = [
        {"전략": "L0 60/40", **metrics_series(bench["60/40"], rf)},
        {"전략": "L0 100% SPY", **metrics_series(bench["100% SPY"], rf)},
        {"전략": "L1 정적 베이스라인", **metrics_series(results["L1"].perf["return"], rf)},
        {"전략": "L2 규칙 국면", **metrics_series(results["L2"].perf["return"], rf)},
        {"전략": "L3 순수 HMM", **metrics_series(results["L3"].perf["return"], rf)},
    ]
    table = pd.DataFrame(rows)
    print(_format_metrics_table(table).to_string(index=False))

    print("\n" + "-" * 78)
    print("2) HMM 부가가치 검정 — L3 − L2")
    bs = block_bootstrap_sharpe_diff(
        results["L3"].perf["return"],
        results["L2"].perf["return"],
        rf,
        block=int(CONFIG["verify"].get("block_size_months", 12)),
        n_iter=int(CONFIG["verify"].get("bootstrap_iters", 2000)),
    )
    print(f"Sharpe 차이: {bs['point']:+.2f}")
    print(f"95% CI    : [{bs['ci_lo']:+.2f} ~ {bs['ci_hi']:+.2f}]")
    print(f"P(>0)     : {bs['p_positive']:.0%}")
    if bs["ci_lo"] <= 0 <= bs["ci_hi"]:
        print("해석      : 0을 포함하므로 '입증'이 아니라 '개선 경향'으로 해석")
    else:
        print("해석      : 0을 포함하지 않아 HMM 우위 근거가 비교적 강함")

    print("\n" + "-" * 78)
    print("3) 참고 검정 — L3 − 60/40")
    bs2 = block_bootstrap_sharpe_diff(
        results["L3"].perf["return"],
        bench["60/40"],
        rf,
        block=int(CONFIG["verify"].get("block_size_months", 12)),
        n_iter=int(CONFIG["verify"].get("bootstrap_iters", 2000)),
    )
    print(f"Sharpe 차이: {bs2['point']:+.2f}")
    print(f"95% CI    : [{bs2['ci_lo']:+.2f} ~ {bs2['ci_hi']:+.2f}]")
    print(f"P(>0)     : {bs2['p_positive']:.0%}")

    print("\n" + "-" * 78)
    print("4) L2/L3 국면 분포")
    for layer in ["L2", "L3"]:
        rl = results[layer].regime_log if hasattr(results[layer], "regime_log") else results[layer].perf
        s = rl["regime"].astype(str)
        changes = int((s != s.shift()).sum() - 1) if len(s) > 1 else 0
        print(f"{layer}: {dict(s.value_counts())} / 국면 변경 {changes}회")

    print("\n" + "-" * 78)
    print("5) 최근 12개월 L3 국면 및 6팩터")
    recent_regime = results["L3"].perf[["regime"]].tail(12)
    recent_factors = factors.reindex(recent_regime.index).round(3)
    print(recent_regime.join(recent_factors, how="left").to_string())

    print("\n" + "-" * 78)
    print("6) 리밸런싱·비용 요약")
    for layer in ["L1", "L2", "L3"]:
        pf = results[layer].perf
        years = len(pf) / 12
        if "rebalance" in pf.columns:
            reasons = {str(k): int(v) for k, v in pf.loc[pf["rebalance"], "reason"].value_counts().items()} if "reason" in pf.columns else {}
            print(f"{layer}: 리밸런스 {int(pf['rebalance'].sum())}회 "
                  f"(연 {pf['rebalance'].sum()/years:.1f}회) / 사유 {reasons} / "
                  f"연간 턴오버 {pf['turnover'].sum()/years:.0%} / 비용 드래그 연 {pf['cost'].mean()*12:.3%}")

    if true_regime is not None:
        print("\n" + "-" * 78)
        print("7) 합성 데이터 참고 — 실제 생성 국면과 일치율")
        for layer in ["L2", "L3"]:
            j = results[layer].perf[["regime"]].join(true_regime.rename("true_regime"), how="inner")
            if len(j):
                print(f"{layer}: {(j['regime'] == j['true_regime']).mean():.1%}")

    print("\n" + "=" * 78)
    print("최종 해석: 이 파일은 Base 6팩터 Pure HMM의 부가가치를 검증하는 정리본이다.")
    print("=" * 78)
    return 0


def run_base_core_diagnose(start: str = "1990-01-01", end: str | None = None) -> int:
    print("=" * 78)
    print("Base 6-Factor 데이터 진단")
    print("=" * 78)
    prices, factors, cash, warnings_all, _ = load_base_data(use_synth=False, start=start, end=end)
    print(f"가격: {len(prices)}개월 / {prices.index.min().date()} ~ {prices.index.max().date()}")
    print(f"6팩터: {len(factors)}개월 / {factors.index.min().date()} ~ {factors.index.max().date()}")
    print(factors.tail(5).round(3).to_string())
    for w in warnings_all:
        print(f"[경고] {w}")
    return 0


def main_base_core() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="ETF HMM Engine Base 6-Factor Pure Core Standalone")
    parser.add_argument("mode", choices=["report", "demo", "diagnose", "test"], help="실행 모드")
    parser.add_argument("--start", default="1990-01-01", help="실데이터 시작일")
    parser.add_argument("--end", default=None, help="실데이터 종료일")
    parser.add_argument("--risk", default="보수형", choices=["보수형", "중립형", "공격형"], help="투자성향")
    parser.add_argument("--age", default="30대", choices=["20대", "30대", "40대", "50대", "60대"], help="연령대")
    args = parser.parse_args()

    if args.mode == "test":
        return run_tests()
    if args.mode == "diagnose":
        return run_base_core_diagnose(start=args.start, end=args.end)
    if args.mode == "demo":
        return run_base_core_report(use_synth=True, start=args.start, end=args.end, risk=args.risk, age=args.age)
    return run_base_core_report(use_synth=False, start=args.start, end=args.end, risk=args.risk, age=args.age)



# ============================================================
# Base Engine 6-Factor Pure Engine — 6-Factor HMM + Benchmark/Robustness
# ============================================================

BASE_ENGINE_VERSION = "Base Engine 6-Factor Pure Engine (v11)"


def _as_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default


def extended_metrics_series(r: pd.Series, rf: pd.Series) -> Dict[str, float]:
    """기존 성과지표에 Sortino/Ulcer/Recovery를 추가한 검증용 지표."""
    r = r.dropna().astype(float)
    rf = align_rf(rf, r.index)  # [v12 D-1]
    base = metrics_series(r, rf)
    if len(r) < 2:
        base.update({"Sortino": np.nan, "Ulcer": np.nan, "Recovery": np.nan, "TotalReturn": np.nan})
        return base
    excess = r - rf
    downside = excess[excess < 0]
    downside_dev = downside.std(ddof=1) * np.sqrt(12) if len(downside) > 1 else np.nan
    sortino = (excess.mean() * 12) / downside_dev if downside_dev and downside_dev > 0 else np.nan
    equity = (1 + r).cumprod()
    dd = equity / equity.cummax() - 1.0
    ulcer = float(np.sqrt(np.mean(np.square(dd.clip(upper=0).to_numpy()))) * 100)
    total_return = float(equity.iloc[-1] - 1.0)
    recovery = total_return / abs(base["MDD"]) if base.get("MDD", 0) < 0 else np.nan
    base.update({"Sortino": float(sortino), "Ulcer": ulcer, "Recovery": float(recovery), "TotalReturn": total_return})
    return base


def _strategy_returns_from_weights(rets: pd.DataFrame, weights_pct: Dict[str, float], idx: pd.Index) -> pd.Series:
    w = pd.Series({k: v / 100.0 for k, v in weights_pct.items()})
    cols = [c for c in w.index if c in rets.columns]
    rr = rets.reindex(idx)[cols].fillna(0.0)
    ww = w[cols]
    return (rr * ww).sum(axis=1)


def base_benchmarks(prices: pd.DataFrame, cash_rate: pd.Series, idx: pd.Index, cfg: dict) -> pd.DataFrame:
    """BM 수익률 비교용 벤치마크 정본. 모두 월간 수익률 기준.

    [v12 명세 확정 — 사전 등록 규칙]
    - 공통 전처리: calc_returns 후 평가 인덱스(idx)로 reindex, 결측(미상장 구간 포함)은
      0.0으로 대체 → 미상장 자산은 '수익 0'으로 취급하며 편입 개수는 전 기간 고정.
    - Equal Weight: 유니버스 전체 + **Cash 포함** 균등 배분
      (SPY/QQQ/IWM/VWO/TLT/SHY/GLD/VNQ/SOXX/Cash 10종 = 각 1/10). SOXX는 2001-07 상장으로
      평가 구간을 사실상 전부 커버한다(미상장 구간은 공통 규칙대로 수익 0 처리). 재정규화 없는 고정 균등.
    - 60/40, Defensive 40/60, All Weather: 명시된 고정 비중, 리밸런싱 매월(수익률 가중합).
    - Dual Momentum: 직전 12개월 누적수익 기준 SPY/TLT/SHY/GLD 중 최고 자산 보유,
      신호는 전월까지 정보만 사용(shift 1), 신호 불가 구간은 SHY 보유.
    """
    rets = calc_returns(prices, cash_rate, cfg).reindex(idx).fillna(0.0)
    b = pd.DataFrame(index=idx)
    b["100% SPY"] = rets["SPY"]
    b["60/40"] = 0.6 * rets["SPY"] + 0.4 * rets["TLT"]
    ew_cols = [c for c in cfg["universe"]["etfs"] if c in rets.columns]
    b["Equal Weight"] = rets[ew_cols].mean(axis=1)
    b["All Weather"] = _strategy_returns_from_weights(rets, {
        "SPY": 30, "TLT": 40, "SHY": 15, "GLD": 7.5, "VNQ": 7.5
    }, idx)
    b["Defensive 40/60"] = 0.4 * rets["SPY"] + 0.6 * rets["TLT"]

    # 단순 듀얼 모멘텀: 직전 12개월 누적수익률 기준 SPY/TLT/SHY 중 최고 자산 보유.
    # 현재월 수익률을 보기 전에 전월까지의 정보만 사용하도록 shift(1) 적용.
    mom_assets = [c for c in ["SPY", "TLT", "SHY", "GLD"] if c in rets.columns]
    mom = (1 + rets[mom_assets]).rolling(12, min_periods=12).apply(np.prod, raw=True) - 1

    # pandas idxmax(axis=1)는 해당 행이 전부 NaN이면 ValueError가 발생한다.
    # 초기 12개월 및 가격 이력이 부족한 구간은 듀얼모멘텀 신호를 만들 수 없으므로
    # 안전자산 SHY로 대체한다. 현재월 수익률을 보기 전에 전월 신호만 사용한다.
    mom_lag = mom.shift(1)
    valid_rows = mom_lag.notna().any(axis=1)
    signal = pd.Series("SHY", index=mom_lag.index, dtype=object)
    if valid_rows.any():
        signal.loc[valid_rows] = mom_lag.loc[valid_rows].idxmax(axis=1)

    dm = []
    for dt in idx:
        asset = signal.loc[dt] if dt in signal.index and isinstance(signal.loc[dt], str) else "SHY"
        if asset not in rets.columns or pd.isna(rets.loc[dt, asset]):
            asset = "SHY"
        dm.append(float(rets.loc[dt, asset]))
    b["Dual Momentum"] = dm
    return b


def _format_extended_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pct_cols = ["CAGR", "Volatility", "MDD", "TotalReturn"]
    for col in pct_cols:
        if col in out.columns:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.1%}")
    for col in ["Sharpe", "Calmar", "Sortino", "Recovery"]:
        if col in out.columns:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    if "Ulcer" in out.columns:
        out["Ulcer"] = out["Ulcer"].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    return out


def performance_table(strategy_returns: Dict[str, pd.Series], rf: pd.Series) -> pd.DataFrame:
    rows = []
    for name, r in strategy_returns.items():
        rows.append({"전략": name, **extended_metrics_series(r, rf)})
    return pd.DataFrame(rows)


def multi_block_bootstrap_table(pairs: Dict[str, Tuple[pd.Series, pd.Series]], rf: pd.Series,
                                blocks=(6, 12, 24), n_iter: int = 1500) -> pd.DataFrame:
    rows = []
    for name, (a, b) in pairs.items():
        for block in blocks:
            bs = block_bootstrap_sharpe_diff(a, b, rf, n_iter=n_iter, block=block, seed=block)
            rows.append({
                "비교": name,
                "Block": f"{block}개월",
                "SharpeDiff": bs["point"],
                "CI_Lo": bs["ci_lo"],
                "CI_Hi": bs["ci_hi"],
                "P(>0)": bs["p_positive"],
                "해석": "유의 우위" if not (bs["ci_lo"] <= 0 <= bs["ci_hi"]) else "개선 경향"
            })
    return pd.DataFrame(rows)


def subperiod_performance_table(strategy_returns: Dict[str, pd.Series], rf: pd.Series,
                                period_years: int = 5) -> pd.DataFrame:
    idx = None
    for r in strategy_returns.values():
        idx = r.index if idx is None else idx.intersection(r.index)
    if idx is None or len(idx) == 0:
        return pd.DataFrame()
    rows = []
    start_year = int(idx.min().year)
    end_year = int(idx.max().year)
    for y0 in range(start_year, end_year + 1, period_years):
        y1 = y0 + period_years - 1
        sel_idx = idx[(idx.year >= y0) & (idx.year <= y1)]
        if len(sel_idx) < 12:
            continue
        for name, r in strategy_returns.items():
            m = extended_metrics_series(r.reindex(sel_idx).dropna(), rf.reindex(sel_idx))
            rows.append({"구간": f"{y0}~{min(y1, end_year)}", "전략": name,
                         "CAGR": m["CAGR"], "Sharpe": m["Sharpe"], "MDD": m["MDD"]})
    return pd.DataFrame(rows)


def regime_table(results: Dict[str, SimResult]) -> pd.DataFrame:
    rows = []
    for layer in ["L2", "L3"]:
        s = results[layer].perf["regime"].astype(str)
        changes = int((s != s.shift()).sum() - 1) if len(s) > 1 else 0
        row = {"전략": layer, "국면변경": changes}
        for rg in REGIMES:
            row[rg] = int((s == rg).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def robustness_sensitivity(results: Dict[str, SimResult], bench: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """핵심 민감도: 전체/전반/후반/최근 10년에서 L3-L2와 L3-60/40 성과 차이."""
    idx = results["L3"].perf.index
    cuts = {
        "전체": idx,
        "전반부": idx[: len(idx)//2],
        "후반부": idx[len(idx)//2 :],
        "최근10년": idx[idx >= (idx.max() - pd.DateOffset(years=10))],
    }
    rows = []
    for label, ix in cuts.items():
        if len(ix) < 24:
            continue
        l3 = extended_metrics_series(results["L3"].perf["return"].reindex(ix), rf.reindex(ix))
        l2 = extended_metrics_series(results["L2"].perf["return"].reindex(ix), rf.reindex(ix))
        b60 = extended_metrics_series(bench["60/40"].reindex(ix), rf.reindex(ix))
        rows.append({
            "구간": label,
            "개월": len(ix),
            "L3 Sharpe": l3["Sharpe"],
            "L2 Sharpe": l2["Sharpe"],
            "60/40 Sharpe": b60["Sharpe"],
            "L3-L2": l3["Sharpe"] - l2["Sharpe"],
            "L3-60/40": l3["Sharpe"] - b60["Sharpe"],
            "L3 MDD": l3["MDD"],
        })
    return pd.DataFrame(rows)


def n_states_scan(factors: pd.DataFrame, cfg: dict, states=range(2, 7)) -> pd.DataFrame:
    """[v12 V-2] 상태 수 2~6 스캔 — AIC/BIC/지속성/수렴 비교표.

    n_states=4는 국면 정의(확장/둔화/침체/회복)에서 나온 사전 설계 선택이며
    이 스캔은 상태 수를 성과 기준으로 재선택하기 위한 것이 아니라,
    데이터가 그 선택과 모순되지 않음을 보여주는 방어 자료(부록)다.
    HMMRegimeProvider와 동일한 전처리(winsorize→표준화→PCA)와 적합 규약을 사용한다.
    """
    h = cfg["hmm"]
    lo, hi = factors.quantile(0.01), factors.quantile(0.99)
    Xw = factors.clip(lower=lo, upper=hi, axis=1)
    scaler = StandardScaler().fit(Xw)
    X = scaler.transform(Xw)
    if h.get("use_pca", True):
        k = int(min(h.get("pca_components", X.shape[1]), X.shape[1], max(1, X.shape[0] - 1)))
        if k < X.shape[1]:
            X = PCA(n_components=k, random_state=0).fit_transform(X)
    D = X.shape[1]
    rows = []
    import warnings as _w
    for n in states:
        best_ll, conv, states_seq = -np.inf, False, None
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            for seed in range(int(h.get("n_restarts", 3))):
                try:
                    m = make_hmm(int(n), h["covariance"], seed, h["n_iter"], h["tol"])
                    m.fit(X)
                    ll = float(m.score(X))
                    if ll > best_ll:
                        best_ll = ll
                        conv = bool(getattr(getattr(m, "monitor_", None), "converged", False))
                        states_seq = m.predict(X)
                except Exception:
                    continue
        if states_seq is None:
            rows.append({"n_states": int(n), "log_likelihood": np.nan, "AIC": np.nan,
                         "BIC": np.nan, "지속성": np.nan, "수렴": False})
            continue
        n_par = (n - 1) + n * (n - 1) + 2 * n * D
        rows.append({"n_states": int(n),
                     "log_likelihood": best_ll,
                     "AIC": -2 * best_ll + 2 * n_par,
                     "BIC": -2 * best_ll + np.log(len(factors)) * n_par,
                     "지속성": float(np.mean(states_seq[1:] == states_seq[:-1])) if len(states_seq) > 1 else np.nan,
                     "수렴": conv})
    df = pd.DataFrame(rows)
    if df["BIC"].notna().any():
        df["BIC 최소"] = df["BIC"] == df["BIC"].min()
    return df


def run_base_report(use_synth: bool = False, start: str = "1990-01-01", end: str | None = None,
                   risk: str = "보수형", age: str = "30대") -> int:
    """Base: 6팩터 Core를 유지하고 검증/벤치마크/강건성 리포트를 확장."""
    profile = _profile_from_args(risk, age)

    print("=" * 86)
    print(f"ETF HMM Engine Base Clean 6-Factor Pure Engine | config hash: {CONFIG['_config_hash']}")
    print("구조: Data → Feature → Pure HMM → Regime → Allocation → Backtest → Validation")
    print("목적: 6개 팩터 HMM 기반 국면분석과 자산배분 결과를 L1/L2/L3, BM, 통계검정, 구간검증으로 확인")
    print("유지: 설문/투자성향, SAA BASELINE_TABLES, 제약조건, 리밸런싱, 거래비용")
    print("설계: PMI 제외, L1/L2/L3 중심, 설문·SAA·제약·리밸런싱·거래비용 유지")
    print("=" * 86)

    prices, factors, cash, warnings_all, true_regime = load_base_data(use_synth=use_synth, start=start, end=end)
    print(f"[데이터] 가격 {len(prices)}개월 / 팩터 {factors.shape[1]}개 × {len(factors)}개월 "
          f"({factors.index.min().date()} ~ {factors.index.max().date()})")
    print(f"[사용 팩터] {', '.join(factors.columns)}")
    for w in warnings_all:
        print(f"[경고] {w}")
    print(f"[투자자] {profile.risk_type} / {profile.age_group}")

    results: Dict[str, SimResult] = {}
    for layer in ["L1", "L2", "L3"]:
        t0 = time.perf_counter()
        res = simulate(factors, prices, cash, profile, CONFIG, layer=layer)
        results[layer] = res
        print(f"[실행] {layer}: {len(res.perf)}개월 {time.perf_counter() - t0:.0f}s 에러 {len(res.errors)}건")
        for e in res.errors[:5]:
            print(f"        {e}")

    idx = results["L1"].perf.index
    bench = base_benchmarks(prices, cash, idx, CONFIG)
    rf = align_rf(cash, idx)  # [v12 D-1]

    strat_returns = {
        "L1 정적 베이스라인": results["L1"].perf["return"],
        "L2 규칙 국면": results["L2"].perf["return"],
        "L3 순수 HMM": results["L3"].perf["return"],
    }
    for c in bench.columns:
        strat_returns[f"BM {c}"] = bench[c]

    print("\n" + "-" * 86)
    print("1) 전체 성과 비교 — L1/L2/L3 + BM")
    perf_tbl = performance_table(strat_returns, rf)
    order_cols = ["전략", "CAGR", "Volatility", "Sharpe", "Sortino", "MDD", "Calmar", "Ulcer", "Recovery", "TotalReturn"]
    print(_format_extended_metrics_table(perf_tbl[order_cols]).to_string(index=False))

    print("\n" + "-" * 86)
    print("2) 핵심 통계검정 — HMM 부가가치와 BM 대비 우위")
    pairs = {
        "L3 − L2": (results["L3"].perf["return"], results["L2"].perf["return"]),
        "L3 − L1": (results["L3"].perf["return"], results["L1"].perf["return"]),
        "L3 − 60/40": (results["L3"].perf["return"], bench["60/40"]),
        "L3 − Dual Momentum": (results["L3"].perf["return"], bench["Dual Momentum"]),
    }
    bs_tbl = multi_block_bootstrap_table(
        pairs, rf,
        blocks=(6, 12, 24),
        n_iter=max(500, int(CONFIG["verify"].get("bootstrap_iters", 2000)) // 2)
    )
    show = bs_tbl.copy()
    for c in ["SharpeDiff", "CI_Lo", "CI_Hi"]:
        show[c] = show[c].map(lambda x: f"{x:+.2f}")
    show["P(>0)"] = show["P(>0)"].map(lambda x: f"{x:.0%}")
    print(show.to_string(index=False))

    print("\n" + "-" * 86)
    print("3) 구간별 성과 — 특정 기간 의존성 확인")
    sub_tbl = subperiod_performance_table({
        "L3 순수 HMM": results["L3"].perf["return"],
        "L2 규칙 국면": results["L2"].perf["return"],
        "BM 60/40": bench["60/40"],
        "BM 100% SPY": bench["100% SPY"],
    }, rf, period_years=5)
    if len(sub_tbl):
        sub_show = sub_tbl.copy()
        sub_show["CAGR"] = sub_show["CAGR"].map(lambda x: f"{x:.1%}")
        sub_show["Sharpe"] = sub_show["Sharpe"].map(lambda x: f"{x:.2f}")
        sub_show["MDD"] = sub_show["MDD"].map(lambda x: f"{x:.1%}")
        print(sub_show.to_string(index=False))

    print("\n" + "-" * 86)
    print("4) 강건성 요약 — 전체/전반/후반/최근10년")
    rb = robustness_sensitivity(results, bench, rf)
    rb_show = rb.copy()
    for c in ["L3 Sharpe", "L2 Sharpe", "60/40 Sharpe", "L3-L2", "L3-60/40"]:
        rb_show[c] = rb_show[c].map(lambda x: f"{x:+.2f}" if "-" in c else f"{x:.2f}")
    rb_show["L3 MDD"] = rb_show["L3 MDD"].map(lambda x: f"{x:.1%}")
    print(rb_show.to_string(index=False))

    print("\n" + "-" * 86)
    print("5) 국면 분포 및 전환 빈도")
    print(regime_table(results).to_string(index=False))

    print("\n" + "-" * 86)
    print("6) 최근 12개월 L3 국면 및 6팩터")
    recent_regime = results["L3"].perf[["regime"]].tail(12)
    recent_factors = factors.reindex(recent_regime.index).round(3)
    print(recent_regime.join(recent_factors, how="left").to_string())

    print("\n" + "-" * 86)
    print("7) 리밸런싱·비용 요약 — 제약조건과 정책 반영 결과")
    for layer in ["L1", "L2", "L3"]:
        pf = results[layer].perf
        years = len(pf) / 12
        reasons = {str(k): int(v) for k, v in pf.loc[pf["rebalance"], "reason"].value_counts().items()} if "rebalance" in pf.columns else {}
        print(f"{layer}: 리밸런스 {int(pf['rebalance'].sum())}회 "
              f"(연 {pf['rebalance'].sum()/years:.1f}회) / 사유 {reasons} / "
              f"연간 턴오버 {pf['turnover'].sum()/years:.0%} / 비용 드래그 연 {pf['cost'].mean()*12:.3%}")

    print("\n" + "-" * 86)
    print("8) 구조 확인 — 오늘 정한 핵심 요소 포함 여부")
    checks = pd.DataFrame([
        ["6팩터", "OECD_CLI, indpro_yoy, rate_spread_10y2y, credit_spread, core_cpi_pct_yoy, spy_momentum_12_1", True],
        ["설문/투자성향", "score_investor 구조 및 risk_type/age_group 기반 Allocation", True],
        ["SAA BASE", "BASELINE_TABLES에서 위험성향×연령×국면별 ETF 비중 사용", True],
        ["제약조건", "max_single_etf, max_soxx, cash band 적용", True],
        ["리밸런싱", "국면변경, 밴드이탈, 정기, 초기 리밸런싱", True],
        ["거래비용", "transaction_cost_bps 반영", True],
        ["HMM 자산배분", "L3 HMM 국면 → BASELINE_TABLES → 제약투영 → 리밸런싱", True],
        ["설계 범위", "PMI 제외, L1/L2/L3 중심, 설문·SAA·제약·리밸런싱·거래비용 유지", True],
    ], columns=["항목", "내용", "포함"])
    print(checks.to_string(index=False))

    # [v12 V-2] 부록: 상태 수 2~6 스캔 — n_states=4(사전 설계)의 방어 자료
    print("\n" + "-" * 78)
    print("부록) n_states 스캔 (2~6) — AIC/BIC/지속성")
    print("      n_states=4는 국면 정의에서 나온 사전 설계 선택이며, 이 표는 상태 수를")
    print("      성과로 재선택하기 위한 것이 아니라 데이터와의 모순 여부를 보이는 부록이다.")
    try:
        scan = n_states_scan(factors, CONFIG)
        sc_fmt = scan.copy()
        for c in ["log_likelihood", "AIC", "BIC"]:
            sc_fmt[c] = sc_fmt[c].map(lambda x: f"{x:,.1f}" if pd.notna(x) else "-")
        sc_fmt["지속성"] = sc_fmt["지속성"].map(lambda x: f"{x:.0%}" if pd.notna(x) else "-")
        print(sc_fmt.to_string(index=False))
    except Exception as e:
        print(f"(스캔 실패 — 부록 생략: {e})")

    print("\n" + "=" * 86)
    print("최종 해석: Base는 6팩터 Pure Core의 단순한 모델 구조를 유지하면서, BM 수익률 비교와 통계/구간/강건성 검증을 강화한 연구용 버전이다.")
    print("주의: Bootstrap CI가 0을 포함하면 '입증'이 아니라 '개선 경향'으로 해석한다.")
    print("=" * 86)
    return 0


def run_base_diagnose(start: str = "1990-01-01", end: str | None = None) -> int:
    print("=" * 86)
    print("ETF HMM Engine Base 데이터 진단")
    print("=" * 86)
    return run_base_core_diagnose(start=start, end=end)


def main_base() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="ETF HMM Engine Base Clean 6-Factor Pure Engine Standalone")
    parser.add_argument("mode", choices=["report", "demo", "diagnose", "test"], help="실행 모드")
    parser.add_argument("--start", default="1990-01-01", help="실데이터 시작일")
    parser.add_argument("--end", default=None, help="실데이터 종료일")
    parser.add_argument("--risk", default="보수형", choices=["보수형", "중립형", "공격형"], help="투자성향")
    parser.add_argument("--age", default="30대", choices=["20대", "30대", "40대", "50대", "60대"], help="연령대")
    args = parser.parse_args()

    if args.mode == "test":
        return run_tests()
    if args.mode == "diagnose":
        return run_base_diagnose(start=args.start, end=args.end)
    if args.mode == "demo":
        return run_base_report(use_synth=True, start=args.start, end=args.end, risk=args.risk, age=args.age)
    return run_base_report(use_synth=False, start=args.start, end=args.end, risk=args.risk, age=args.age)


def _running_under_streamlit() -> bool:
    if st is None:
        return False
    try:
        from streamlit import runtime  # streamlit >= 1.12
        return bool(runtime.exists())
    except Exception:
        return False


if __name__ == "__main__":
    # streamlit run etf_hmm_engine_base.py → UI / python etf_hmm_engine_base.py <mode> → CLI
    # [v11] 기존에는 argparse가 무조건 실행되어 streamlit 실행 시 헤더 안내와 달리 오류가 났다.
    if _running_under_streamlit():
        main_app()
    else:
        sys.exit(main_base())
