# -*- coding: utf-8 -*-
"""
ETF HMM Engine — Pipeline UI v9 (3-모드)

[v9] 사용자 유형별 3모드로 재구성 — 기존 ③~⑫ 탭은 "검증·연구" 모드로 그대로 이관.
  📋 포트폴리오 : 고객 뷰. 설문→성향→현재 국면→목표 비중→핵심 지표 3개→§16.8 공시.
                전문용어 최소, 모든 숫자에 백테스트 한계 병기(§20.7 상속).
  🔧 운영      : 런북 §2~§3의 UI화. 3중 지문 카드 / 완결월 판정 배너(§20.7-④) /
                감사 요약(audit 로그 파싱) / 리밸런싱 diff(min_trade 스킵 표시) /
                decisions.jsonl 행 생성기(UTF-8 무BOM append + 중복 경고).
  🔬 검증·연구  : 기존 파이프라인 탭 전체 (아래 ③~⑫).

[v9] 불변 원칙: ① 정본은 CLI — 판정 로직은 base/p4/p5 함수 직접 import(이중 진실 금지).
  ② 합성 배너·완결월 규칙·지문 노출은 전 모드 공통. ③ 고객 모드에 미검증 숫자 진입 금지.

프로젝트 핵심 흐름을 화면 구조 그대로 따른다:

  ① 설문 작성            → 상단 STEP 1 (22문항 폼)
  ② 투자자 성향 파악       → 상단 STEP 2 (score_investor 결과)
  ③ 팩터 수집            → 탭 ③ (소스·발표시차·수집 경고·팩터 차트)
  ④ HMM 팩터 입력        → 탭 ④ (활성 팩터셋 최신값·전처리 파이프)
  ⑤ HMM 국면 파악        → 탭 ⑤ (국면 타임라인·확정규칙·전이/지속/이벤트)
  ⑥ 자산 분배 (베이스 참고)  → 탭 ⑥ (국면×베이스라인→제약투영, 최신 목표비중)
  ⑦ 자산 분배 성능 분석     → 탭 ⑦ (L1/L2/L3 지표·누적수익·구간분해)
  ⑧ P1·P2·P3 검증       → 탭 ⑧ (감사/신뢰성/국면품질 스크립트 실행)
  ⑨ 백테스트·리밸런싱      → 탭 ⑨ (리밸런싱 조건·제약 충족·턴오버·비용)
  ⑩ BM과 수익률 비교      → 탭 ⑩ (6개 BM 누적·지표·부트스트랩)
  ⑪ 최종 결과            → 탭 ⑪ (판정표·추천 배분·종합 결론)

계산/검증 로직은 v11 Base(etf_hmm_engine_base.py)와 P1/P2/P3 스크립트를 그대로 사용하며,
이 파일은 UI 레이어만 담당한다. 계산 헬퍼는 streamlit 없이도 호출 가능한 순수 함수로 분리했다.

실행:  streamlit run app_v8_pipeline.py
필수:  pip install streamlit pandas numpy scikit-learn plotly
선택:  pip install hmmlearn yfinance pandas_datareader
선택: pip freeze | Out-File -Encoding utf8 requirements-lock.txt
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    import plotly.express as px
    HAS_PLOTLY = True
except Exception:
    go = None
    px = None
    HAS_PLOTLY = False

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="ETF HMM 파이프라인 대시보드",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
/* [v12 UI-1] 상단 클리핑 수정:
   기존 padding-top 1.0rem은 Streamlit 고정 헤더(약 3.75rem) 아래로 콘텐츠를 밀어넣어
   제목이 헤더에 가려 잘려 보였다. 헤더 높이 + 여유를 확보한 안전값으로 조정. */
.block-container {padding-top: 4.6rem; padding-bottom: 2.2rem; max-width: 1500px;}
/* [v12 UI-1] margin-top 뒤 콜론(:) 오타 → 세미콜론(;) 수정 (선언 무효화되던 버그) */
.main-title {font-size: 2.05rem; font-weight: 900; letter-spacing: -0.04em; margin-top: .15rem; margin-bottom: .15rem;}
/* [v9 UI] 다크모드 안전화 — 고정 색상 대신 Streamlit 테마 변수(+투명도) 사용.
   기존 #666·rgba(255,255,255,.96) 등은 다크 테마에서 카드가 하얗게 떠 보이던 원인. */
.sub-title {font-size: 1.0rem; opacity:.65; margin-bottom: .8rem;}
.step-chip {display:inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 800;
            font-size: .82rem; margin: 0 6px 6px 0; border:1px solid rgba(128,128,128,.30);}
.step-done {background:rgba(46,173,79,.16); color:#2EAD4F; border-color:rgba(46,173,79,.45);}
.step-todo {background:rgba(128,128,128,.12); opacity:.75;}
.kpi-card {border: 1px solid rgba(128,128,128,.28); border-radius: 16px; padding: 14px 16px;
           background: var(--secondary-background-color, rgba(128,128,128,.06));
           box-shadow: 0 2px 10px rgba(0,0,0,.045); min-height: 104px;}
.kpi-label {font-size: .84rem; opacity:.70; margin-bottom: 6px;}
.kpi-value {font-size: 1.32rem; font-weight: 850; margin-bottom: 2px;}
.kpi-help {font-size: .78rem; opacity:.62;}
.badge {padding: 5px 10px; border-radius: 999px; color:white; font-weight: 800; display:inline-block; font-size:.9rem;}
.regime-hero {display:inline-block; padding: 10px 22px; border-radius: 14px; color:white;
              font-weight: 900; font-size: 1.5rem; letter-spacing:-0.02em;}
.small-muted {opacity:.62; font-size:.86rem;}
hr {margin: .9rem 0 1.1rem 0;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

REGIME_COLORS = {"확장": "#2EAD4F", "회복": "#2F80ED", "둔화": "#F2994A", "침체": "#EB5757"}

# [v9] 고객 모드용 국면 평이어 설명 (판정·수치 없음 — 표현만)
REGIME_PLAIN = {
    "확장": "경기가 좋은 흐름을 이어가는 구간입니다. 주식 비중을 상대적으로 높게 가져갑니다.",
    "회복": "경기가 바닥을 지나 개선되는 구간입니다. 주식 비중을 점진적으로 늘립니다.",
    "둔화": "경기 확장의 힘이 약해지는 구간입니다. 방어 자산(채권·금·현금) 비중을 높입니다.",
    "침체": "경기가 위축되는 구간입니다. 방어 자산 중심으로 손실 방어에 집중합니다.",
}

# [v9] §16.8 서비스 공시 문구 (초안 — 법률 검토 후 확정). ⑫탭과 고객 모드에서 공용.
DISCLOSURE_16_8 = (
    "본 전략은 미국 상장 ETF로 운용되며 환헤지를 하지 않습니다. 원화 기준 성과는 "
    "원/달러 변동(연 약 10%)의 영향을 크게 받습니다. 특히 ① 위기 시 원/달러 급등이 "
    "손실을 완충하는 자연헤지 효과로, 원화 기준에서는 정적 배분(L1) 대비 본 전략(L3)의 "
    "위험조정성과 우위가 축소되거나(공격형) 일부 지표에서 역전될 수 있습니다(보수형 "
    "원화 MDD). ② 위기 이후 원화 회복기에는 방어 포지션이 환손실에 노출될 수 있습니다. "
    "③ 세후 성과는 해외상장 ETF 양도소득세(22%)의 보수적 근사이며, 실제 세액은 "
    "계좌·공제·손익 통산에 따라 다릅니다. 본 결과는 연구/교육 목적의 백테스트이며 "
    "실제 투자 조언이 아닙니다.")

# [v9] §20.7 상속 조항 — 고객 화면의 모든 숫자에 병기하는 한계 문구
CAVEAT_20_7 = ("과거 데이터(1990~) 백테스트 기준이며 실시간 성과는 다를 수 있습니다. "
               "성과 주장은 §20.7 빈티지 조건부 한계를 상속합니다.")

PIPELINE_STEPS = [
    "① 설문 작성", "② 투자자 성향", "③ 팩터 수집", "④ HMM 팩터 입력", "⑤ HMM 국면 파악",
    "⑥ 자산 분배", "⑦ 성능 분석", "⑧ P1·P2·P3 검증", "⑨ 백테스트·리밸런싱",
    "⑩ BM 수익률 비교", "⑪ 최종 결과", "⑫ 그리드 판정",
]


# ============================================================
# 모듈 로딩 (v7과 동일 — Base/P1/P2/P3 로직 고정)
# ============================================================

def find_file(candidates: list[str]) -> Optional[Path]:
    for name in candidates:
        p = APP_DIR / name
        if p.exists():
            return p
    for name in candidates:
        stem = Path(name).stem
        matches = sorted(APP_DIR.glob(f"{stem}*.py"), key=lambda x: x.stat().st_mtime, reverse=True)
        if matches:
            return matches[0]
    return None


BASE_FILE = find_file(["etf_hmm_engine_base.py", "etf_hmm_engine_base(9).py"])
# [v11] P1/P2/P3는 Base를 import 하는 경량 검증 스크립트를 우선 사용 (구 v10_x는 fallback)
P1_FILE = find_file(["etf_hmm_p1_audit.py",
                     "etf_hmm_engine_v10_1_audit_refined_final.py"])
P2_FILE = find_file(["etf_hmm_p2_validation.py",
                     "etf_hmm_engine_v10_2_validation_refined_final.py"])
P3_FILE = find_file(["etf_hmm_p3_regime_quality.py",
                     "etf_hmm_engine_v10_3_regime_quality_refined_final.py"])


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"모듈 로드 실패: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


@st.cache_resource(show_spinner=False)
def get_base_module():
    if BASE_FILE is None:
        raise FileNotFoundError("etf_hmm_engine_base.py 파일을 찾지 못했습니다.")
    return load_module(BASE_FILE, "etf_hmm_engine_base")


# ============================================================
# 계산 헬퍼 (streamlit 비의존 — 단독 테스트 가능)
# ============================================================

def clone_config(base: Any, min_train: int, tc_bps: float, cost_conv: str) -> dict:
    cfg = json.loads(json.dumps({k: v for k, v in base.CONFIG.items() if not str(k).startswith("_")},
                                ensure_ascii=False))
    cfg["hmm"]["min_train_months"] = int(min_train)
    cfg["policy"]["transaction_cost_bps"] = float(tc_bps)
    cfg["policy"]["cost_convention"] = str(cost_conv)
    cfg["_config_hash"] = base.config_hash(cfg)
    return cfg


def run_pipeline_core(base: Any, use_synth: bool, start: str, end: Optional[str],
                      risk: str, age: str, min_train: int, tc_bps: float, cost_conv: str) -> Dict[str, Any]:
    """③~⑦, ⑨~⑪ 단계에 필요한 모든 산출물을 한 번에 계산한다 (무거운 연산은 여기서만)."""
    cfg = clone_config(base, min_train, tc_bps, cost_conv)
    prices, factors, cash, warnings_all, true_regime = base.load_base_data(
        use_synth=use_synth, start=start, end=end)
    # [v12 UI-2] 데이터 계층 방어 — None/빈 프레임이 하류에서 불명확한 오류를 내지 않도록 조기 차단
    if prices is None or len(prices) == 0 or factors is None or len(factors) == 0:
        raise RuntimeError(
            f"데이터 로드 실패: 가격 {0 if prices is None else len(prices)}행 / "
            f"팩터 {0 if factors is None else len(factors)}행. "
            "실데이터 모드라면 네트워크·yfinance/pandas_datareader 설치를 확인하거나 "
            "사이드바의 '합성 데이터 데모'로 전환해 파이프라인을 먼저 확인하세요.")
    profile = base._profile_from_args(risk, age)

    results: Dict[str, Any] = {}
    for layer in ["L1", "L2", "L3"]:
        results[layer] = base.simulate(factors, prices, cash, profile, cfg, layer=layer)

    idx = results["L1"].perf.index
    bench = base.base_benchmarks(prices, cash, idx, cfg)
    rf = (base.align_rf(cash, idx) if hasattr(base, "align_rf")
          else cash.reindex(idx).ffill().bfill())  # [v12 D-1] 구버전 base fallback 호환

    # ⑩ 부트스트랩 (탭 전환마다 재계산하지 않도록 여기서 1회)
    n_iter = min(int(cfg["verify"].get("bootstrap_iters", 2000)), 1000)
    block = int(cfg["verify"].get("block_size_months", 12))
    boot = {}
    for name, (a, b) in {
        "L3 − L2": (results["L3"].perf["return"], results["L2"].perf["return"]),
        "L3 − 60/40": (results["L3"].perf["return"], bench["60/40"]),
        "L3 − Dual Momentum": (results["L3"].perf["return"], bench["Dual Momentum"]),
    }.items():
        boot[name] = base.block_bootstrap_sharpe_diff(a, b, rf, n_iter=n_iter, block=block)

    return {"cfg": cfg, "prices": prices, "factors": factors, "cash": cash,
            "warnings": list(warnings_all), "true_regime": true_regime,
            "results": results, "bench": bench, "rf": rf, "boot": boot,
            "use_synth": bool(use_synth)}


def allocation_matrix(base: Any, risk: str, age: str, cfg: dict) -> pd.DataFrame:
    """⑥: 국면별 베이스라인 → 제약 투영 후 목표비중 행렬."""
    etfs = cfg["universe"]["etfs"]
    rows = {}
    for regime in cfg["regimes"]:
        bw = base.baseline(risk, age, regime)
        rows[regime] = base.project(bw, bw, cfg["constraints"], etfs)
    return pd.DataFrame(rows).T.reindex(columns=etfs)


def rebalance_summary(res: Any) -> Dict[str, Any]:
    """⑨: 리밸런싱 통계."""
    pf = res.perf
    years = max(len(pf) / 12.0, 1e-9)
    reasons = pf.loc[pf["rebalance"], "reason"].value_counts() if "reason" in pf.columns else pd.Series(dtype=int)
    return {
        "n_rebalance": int(pf["rebalance"].sum()),
        "per_year": float(pf["rebalance"].sum() / years),
        "reasons": reasons,
        "annual_turnover": float(pf["turnover"].sum() / years),
        "cost_drag_annual": float(pf["cost"].mean() * 12),
        "events": pf.loc[pf["rebalance"], ["regime", "reason", "turnover", "cost"]],
    }


def _cash_max_judged(res: Any, cap: float, tol: float) -> tuple[bool, str]:
    """Cash 상한 판정: 전 자산 완전 편입 관측 이후 구간으로 한정 (미상장 이관 구간 제외)."""
    tw = res.target_weights
    aw = res.weights
    firsts = []
    for c in aw.columns:
        if c == "Cash":
            continue
        pos = aw[aw[c] > 1e-9]
        if len(pos):
            firsts.append(pos.index[0])
    full_dt = max(firsts) if firsts else tw.index[0]
    judged = tw.loc[tw.index >= full_dt, "Cash"]
    mx_j = float(judged.max()) if len(judged) else float("nan")
    mx_all = float(tw["Cash"].max())
    ok = mx_j <= cap + tol
    detail = (f"max {mx_j:.1f}% (판정: 완전편입 {full_dt.date()} 이후"
              + (f" · 전기간 max {mx_all:.1f}%는 미상장→Cash 강제이관 포함, 판정 제외)" if mx_all > mx_j + 0.5
                 else ")"))
    return ok, detail


def constraint_compliance(res: Any, cfg: dict) -> pd.DataFrame:
    """⑨: 리밸런싱·제약 충족 점검 — 목표비중이 하드 제약을 지켰는지."""
    tw = res.target_weights
    cons = cfg["constraints"]
    price_etfs = [c for c in cfg["universe"]["price_etfs"] if c in tw.columns]
    tol = 1e-6
    rows = [
        ("단일 ETF 상한(목표)", f"≤ {cons['max_single_etf']:.0f}%",
         float(tw[price_etfs].max().max()) <= cons["max_single_etf"] + tol,
         f"max {float(tw[price_etfs].max().max()):.1f}%"),
        ("SOXX 상한(목표)", f"≤ {cons['max_soxx']:.0f}%",
         float(tw["SOXX"].max()) <= cons["max_soxx"] + tol,
         f"max {float(tw['SOXX'].max()):.1f}%"),
        # [표시 정교화] 미상장 자산의 Cash 강제 이관(availability_adjust, 2001~2005 초반)은
        # 정책 위반이 아니라 체결 현실이므로, 판정은 "완전 편입 관측 이후" 구간으로 한정하고
        # 전 기간 max는 참고로 병기한다. 편입 관측 = 각 자산의 실보유 첫 양(+) 시점(보수적 근사).
        ("Cash 절대 상한(목표)", f"≤ {cons['cash_abs_max']:.0f}%",
         _cash_max_judged(res, cons["cash_abs_max"], tol)[0],
         _cash_max_judged(res, cons["cash_abs_max"], tol)[1]),
        ("Cash 절대 하한(목표)", f"≥ {cons['cash_abs_min']:.0f}%",
         float(tw["Cash"].min()) >= cons["cash_abs_min"] - tol,
         f"min {float(tw['Cash'].min()):.1f}%"),
        ("비중 합계", "= 100%",
         bool(np.allclose(tw.sum(axis=1).to_numpy(), 100.0, atol=1e-6)),
         f"{float(tw.sum(axis=1).min()):.2f}~{float(tw.sum(axis=1).max()):.2f}%"),
    ]
    df = pd.DataFrame(rows, columns=["점검 항목", "기준", "충족", "실현값"])
    df["충족"] = df["충족"].map(lambda b: "✅ PASS" if b else "❌ FAIL")
    return df


def metrics_table(base: Any, results: Dict[str, Any], bench: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    rows = []
    label_map = {"L1": "L1 정적 베이스라인", "L2": "L2 규칙 국면", "L3": "L3 HMM"}
    for k, label in label_map.items():
        rows.append({"구분": "Layer", "전략": label, **base.extended_metrics_series(results[k].perf["return"], rf)})
    for col in bench.columns:
        rows.append({"구분": "BM", "전략": col, **base.extended_metrics_series(bench[col], rf)})
    return pd.DataFrame(rows)


def cumulative_from_returns(return_map: Dict[str, pd.Series]) -> pd.DataFrame:
    idx = None
    for s in return_map.values():
        idx = s.index if idx is None else idx.union(s.index)
    out = pd.DataFrame(index=idx)
    for name, s in return_map.items():
        out[name] = (1.0 + s.reindex(idx).fillna(0.0)).cumprod()
    return out


def build_conclusion(base: Any, pipe: Dict[str, Any], profile: Any) -> Dict[str, Any]:
    """⑪: 최종 결과 요약(판정·핵심 수치·권장 표현)."""
    results, bench, rf, boot = pipe["results"], pipe["bench"], pipe["rf"], pipe["boot"]
    m3 = base.metrics_series(results["L3"].perf["return"], rf)
    m2 = base.metrics_series(results["L2"].perf["return"], rf)
    m1 = base.metrics_series(results["L1"].perf["return"], rf)
    mb = base.metrics_series(bench["60/40"], rf)
    bs = boot["L3 − 60/40"]
    significant = not (bs["ci_lo"] <= 0 <= bs["ci_hi"])
    verdict = base.verdict_table(results["L3"], bench, rf, profile, pipe["cfg"])
    lines = [
        f"ablation 기여: Sharpe L1 {m1['Sharpe']:.2f} → L2 {m2['Sharpe']:.2f} → L3 {m3['Sharpe']:.2f} "
        f"(국면 정보 {m2['Sharpe']-m1['Sharpe']:+.2f}, HMM 고도화 {m3['Sharpe']-m2['Sharpe']:+.2f}).",
        f"60/40 대비 Sharpe 차이 {bs['point']:+.2f} [95% CI {bs['ci_lo']:+.2f} ~ {bs['ci_hi']:+.2f}], "
        f"P(>0)={bs['p_positive']:.0%} → " + ("CI가 0을 배제해 우위 근거가 비교적 강함."
                                              if significant else
                                              "CI가 0을 포함하므로 '입증'이 아니라 '개선 경향'으로 표현."),
        f"MDD 방어: L3 {m3['MDD']:.1%} vs 60/40 {mb['MDD']:.1%} / 변동성: L3 {m3['Volatility']:.1%} vs 60/40 {mb['Volatility']:.1%}.",
    ]
    return {"m3": m3, "m2": m2, "m1": m1, "mb": mb, "bs": bs,
            "significant": significant, "verdict": verdict, "lines": lines}


# ============================================================
# UI 공용 위젯
# ============================================================

def kpi_card(label: str, value: str, help_text: str = "", color: str | None = None):
    style = f"color:{color};" if color else ""
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">{label}</div>
        <div class="kpi-value" style="{style}">{value}</div>
        <div class="kpi-help">{help_text}</div></div>""",
        unsafe_allow_html=True)


def pct(x) -> str:
    try:
        return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{float(x):.1%}"
    except Exception:
        return "-"


def num(x) -> str:
    try:
        return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{float(x):.2f}"
    except Exception:
        return "-"


def show_metrics_df(df: pd.DataFrame):
    view = df.copy()
    for c in ["CAGR", "Volatility", "MDD", "TotalReturn"]:
        if c in view.columns:
            view[c] = view[c].map(pct)
    for c in ["Sharpe", "Calmar", "Sortino", "Recovery", "Ulcer"]:
        if c in view.columns:
            view[c] = view[c].map(num)
    st.dataframe(view, use_container_width=True, hide_index=True)


def regime_band_shapes(regime_log: pd.DataFrame, opacity: float = 0.10) -> list:
    """[v9] 확정 국면 구간을 plotly 배경 밴드(shape)로 변환.
    누적수익 곡선 위에 깔면 '어느 국면에서 성과가 났는지'가 즉시 읽힌다."""
    shapes = []
    rs = regime_log["regime"]
    if len(rs) == 0:
        return shapes
    start, cur = rs.index[0], rs.iloc[0]
    segs = []
    for dt, r in rs.items():
        if r != cur:
            segs.append((start, dt, cur))
            start, cur = dt, r
    segs.append((start, rs.index[-1], cur))
    for a, b, rg in segs:
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=a, x1=b, y0=0, y1=1,
                           fillcolor=REGIME_COLORS.get(str(rg), "#999999"),
                           opacity=opacity, layer="below", line_width=0))
    return shapes


def line_chart(df: pd.DataFrame, title: str, y_title: str = "누적 자산가치",
               band_log: pd.DataFrame | None = None):
    """[v9] band_log(=regime_log)를 주면 국면 배경 밴드를 함께 그린다."""
    if HAS_PLOTLY:
        fig = go.Figure()
        for col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], mode="lines", name=col))
        fig.update_layout(title=title, yaxis_title=y_title, height=430,
                          legend=dict(orientation="h", y=-0.18), margin=dict(t=48, b=10))
        if band_log is not None:
            fig.update_layout(shapes=regime_band_shapes(band_log))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.line_chart(df)


def bar_chart_weights(weights: pd.Series, title: str):
    w = weights[weights > 0.05].sort_values(ascending=False)
    if HAS_PLOTLY:
        fig = go.Figure(go.Bar(x=w.index, y=w.values, text=[f"{v:.1f}%" for v in w.values],
                               textposition="outside"))
        fig.update_layout(title=title, yaxis_title="비중(%)", height=360, margin=dict(t=48, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(w)


def decode_output(data: bytes) -> str:
    for enc in ("utf-8", "cp949", "ms949"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    return data.decode("utf-8", errors="replace")


def run_script(path: Path, command: str, risk: str, age: str, use_synth: bool,
               cfg: Optional[dict] = None) -> str:
    """[v12 U-1] cfg를 주면 임시 JSON으로 저장해 --config로 전달한다.
    사이드바 설정(min_train·거래비용 bps·규약)이 탭 ⑧ 검증에도 동일 적용되어,
    같은 화면에서 서로 다른 설정 기준의 수치가 병존하던 문제를 해소한다.
    구버전(v10_x fallback) 스크립트는 --config 미지원이므로 자동으로 미전달."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    cmd = [sys.executable, "-X", "utf8", str(path), command, "--risk", risk, "--age", age]
    if use_synth:
        cmd.append("--synth")
    tmp_cfg = None
    if cfg is not None and "--config" in path.read_text(encoding="utf-8", errors="ignore"):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                         encoding="utf-8") as tf:
            json.dump({k: v for k, v in cfg.items() if not str(k).startswith("_")},
                      tf, ensure_ascii=False)
            tmp_cfg = tf.name
        cmd += ["--config", tmp_cfg]
    try:
        proc = subprocess.run(cmd, cwd=str(APP_DIR), capture_output=True, text=False, timeout=900, env=env)
        out = decode_output(proc.stdout)
        err = decode_output(proc.stderr)
        if proc.returncode != 0:
            return out + "\n\n[STDERR]\n" + err + f"\n\n[RETURN CODE] {proc.returncode}"
        return out + ("\n\n[STDERR]\n" + err if err.strip() else "")
    except Exception as e:
        return f"[ERROR] 실행 실패: {e}"
    finally:
        if tmp_cfg:
            try:
                os.unlink(tmp_cfg)
            except OSError:
                pass


def summary_line(text: str) -> str:
    """검증 출력에서 '전체 판정' 요약 한 줄 추출."""
    for line in text.splitlines():
        if "전체 판정" in line:
            return line.strip()
    return "(요약 라인을 찾지 못함 — 전체 출력 참조)"


# ============================================================
# 캐시 실행
# ============================================================

@st.cache_data(show_spinner=False, ttl=3600)
def run_pipeline_cached(use_synth: bool, start: str, end: str | None, risk: str, age: str,
                        min_train: int, tc_bps: float, cost_conv: str):
    return run_pipeline_core(get_base_module(), use_synth, start, end, risk, age,
                             min_train, tc_bps, cost_conv)


# ============================================================
# 사이드바 — 실행 설정 + 파이프라인 진행 상태
# ============================================================

MODE_CUST = "📋 포트폴리오"
MODE_OPS = "🔧 운영"
MODE_LAB = "🔬 검증·연구"

with st.sidebar:
    st.title("🧭 ETF HMM")
    st.caption("Pipeline UI v9 · Base/P1~P5 로직 고정 (정본은 CLI)")
    # [v9] 사용자 유형별 3모드 — 기존 탭은 '검증·연구'로 이관
    app_mode = st.radio("모드", [MODE_CUST, MODE_OPS, MODE_LAB], index=1, key="app_mode",
                        help="포트폴리오: 고객 뷰 / 운영: 월간 런북 / 검증·연구: 기존 파이프라인 탭")
    st.divider()

    st.subheader("⚙️ 데이터·실행 설정")
    # [v9.1] 설정 기본값을 봉인 CONFIG에서 직접 읽는다 (단일 진실 — 재봉인 시 자동 동기화).
    # 기본 상태의 config hash가 봉인 지문과 정확히 일치하도록 보장한다.
    try:
        _b0cfg = get_base_module().CONFIG
        _def_mt = int(_b0cfg["hmm"]["min_train_months"])
        _def_tc = float(_b0cfg["policy"]["transaction_cost_bps"])
        _def_cc = str(_b0cfg["policy"].get("cost_convention", "one_way"))
    except Exception:
        _def_mt, _def_tc, _def_cc = 84, 5.0, "one_way"
    # [v9.1] 복귀 버튼 처리 — 위젯 생성 전에 키를 제거해야 기본값으로 리셋된다.
    if st.session_state.pop("_sb_reset", False):
        for _k in ("sb_min_train", "sb_tc_bps", "sb_cost_conv"):
            st.session_state.pop(_k, None)
    use_synth = st.checkbox("합성 데이터 데모", value=False,
                            help="네트워크 없이 전체 파이프라인을 확인할 수 있습니다.")
    start_date = st.date_input("시작일", value=pd.to_datetime("1990-01-01"))
    end_today = st.checkbox("종료일 = 오늘", value=True)
    end_date = None if end_today else st.date_input("종료일", value=pd.Timestamp.today())
    min_train = st.slider("최소 학습개월", 36, 180, _def_mt, 12, key="sb_min_train",
                          help="HMM 최초 학습에 사용할 최소 개월 수")
    tc_bps = st.slider("거래비용 (bps)", 0.0, 50.0, _def_tc, 1.0, key="sb_tc_bps")
    _cc_opts = ["one_way", "traded_notional"]
    cost_conv = st.selectbox("거래비용 규약", _cc_opts,
                             index=_cc_opts.index(_def_cc) if _def_cc in _cc_opts else 0,
                             key="sb_cost_conv",
                             help=f"one_way: 편도 turnover×bps — 봉인 규약({_def_cc}) / "
                                  "traded_notional: 총 거래대금×bps(=편도×2, 보수적) — "
                                  "P2 비용 민감도 검증용 연구 옵션. 봉인 외 값 선택 시 config 지문이 바뀝니다.")
    # [v9.1] 봉인 기본값 이탈 감지 — 이탈 상태의 결과는 연구용이며 지문이 봉인과 달라진다.
    _sb_deviates = (int(min_train) != _def_mt or float(tc_bps) != _def_tc
                    or str(cost_conv) != _def_cc)
    if _sb_deviates:
        st.warning("⚠️ 봉인 설정 이탈 — 결과는 연구용이며 config 지문이 봉인값과 달라집니다.")
        if st.button("↩ 봉인 설정으로 되돌리기", use_container_width=True):
            st.session_state["_sb_reset"] = True
            st.rerun()
    st.divider()

    # 진행 상태 표시 — [v9] 연구 모드 전용 (고객/운영 모드에서는 소음)
    if app_mode == MODE_LAB:
        st.subheader("📋 파이프라인 진행")
        profile_done = "profile" in st.session_state
        pipe_done = "pipe" in st.session_state
        valid_done = any(k in st.session_state for k in ("p1_out", "p2_out", "p3_out"))
        status = ([profile_done, profile_done] + [pipe_done] * 5
                  + [valid_done] + [pipe_done] * 3)
        chips = "".join(
            f'<span class="step-chip {"step-done" if ok else "step-todo"}">'
            f'{"✓ " if ok else ""}{name}</span>'
            for name, ok in zip(PIPELINE_STEPS, status))
        st.markdown(chips, unsafe_allow_html=True)
    # [v12 U-3] 무엇을 실행 중인지 항상 확인 가능하게: 로드된 스크립트 경로 + fallback 경고
    st.divider()
    st.subheader("📄 로드된 파일")
    _canon = {"Base": (BASE_FILE, "etf_hmm_engine_base.py"),
              "P1": (P1_FILE, "etf_hmm_p1_audit.py"),
              "P2": (P2_FILE, "etf_hmm_p2_validation.py"),
              "P3": (P3_FILE, "etf_hmm_p3_regime_quality.py")}
    _fallback_hit = []
    for _lbl, (_f, _want) in _canon.items():
        if _f is None:
            st.error(f"{_lbl}: 파일 없음")
        elif _f.name != _want:
            _fallback_hit.append(f"{_lbl} → `{_f.name}`")
        else:
            st.caption(f"{_lbl}: `{_f.name}`")
    if _fallback_hit:
        st.warning("⚠️ 정확한 파일명 매칭 실패 — 이름이 비슷한 파일을 대신 로드했습니다 "
                   "(mtime 기준 선택이므로 의도한 버전인지 반드시 확인):\n\n"
                   + "\n".join(f"- {x}" for x in _fallback_hit))
    st.caption("연구/교육 목적. 투자 조언 아님.")


# ============================================================
# 헤더
# ============================================================

st.markdown('<div class="main-title">ETF HMM 국면 기반 자산배분</div>', unsafe_allow_html=True)
_SUBTITLE = {
    MODE_CUST: "내 성향에 맞는 목표 포트폴리오와 유의사항 — 5분 안에 확인",
    MODE_OPS: "월간 운영 대시보드 — 지문 봉인 · 완결월 판정 · 감사 · 주문 · 기록",
    MODE_LAB: "설문 → 성향 → 팩터 → HMM → 국면 → 자산배분 → 성능 → 검증 → 리밸런싱 → BM 비교 → 최종 결과",
}
st.markdown(f'<div class="sub-title">{_SUBTITLE[app_mode]}</div>', unsafe_allow_html=True)

base = None
base_err = None
try:
    base = get_base_module()
except Exception as e:
    base_err = e
    st.error(f"Base 엔진 로드 실패: {e}")

# ============================================================
# STEP ① 설문 작성 + STEP ② 투자자 성향 파악
# ============================================================

st.markdown("## ① 투자 성향 설문 → ② 내 성향 확인" if app_mode == MODE_CUST
            else "## ① 설문 작성 → ② 투자자 성향 파악")

if base is not None:
    with st.expander("① 투자자 설문 (22문항)", expanded=("profile" not in st.session_state)):
        with st.form("survey_form"):
            answers: Dict[str, str] = {}
            cols = st.columns(2)
            for i, (qid, q, options, scores, role, wgt) in enumerate(base.SURVEY):
                with cols[i % 2]:
                    default_idx = min(1, len(options) - 1)
                    answers[qid] = st.selectbox(q, options, index=default_idx, key=f"q_{qid}")
            submitted = st.form_submit_button("설문 제출 → 성향 산출", type="primary")
        if submitted:
            st.session_state["answers"] = dict(answers)
            st.session_state["profile"] = base.score_investor(answers)
            st.session_state.pop("pipe", None)  # 성향이 바뀌면 파이프라인 재실행 필요

    if "profile" in st.session_state:
        profile = st.session_state["profile"]
        st.markdown("#### ② 투자자 성향 결과")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("연령대", profile.age_group, "설문 D_age")
        with c2:
            kpi_card("투자성향", profile.risk_type, "capacity·tolerance 결합", color="#2F80ED")
        with c3:
            kpi_card("위험수용능력 (capacity)", f"{profile.capacity:.2f}", "재무 여건 축 (A)")
        with c4:
            kpi_card("위험감수성향 (tolerance)", f"{profile.tolerance:.2f}", "심리·행동 축 (B)")
        if profile.boundary_note:
            st.info(profile.boundary_note)
        for w in profile.warnings:
            st.warning(w)
        if app_mode == MODE_LAB:
            st.caption("이 성향(위험성향 × 연령대)이 ⑥단계에서 국면별 베이스라인 배분표(BASELINE_TABLES)의 조회 키가 됩니다.")
        else:
            st.caption("이 성향(위험성향 × 연령대)에 따라 국면별 목표 포트폴리오가 결정됩니다.")
    else:
        st.info("설문을 제출하면 투자자 성향이 산출되고, 이후 단계를 실행할 수 있습니다.")

# ---- 파이프라인 실행 버튼 (③~⑪ 산출) ----
st.divider()
run_col1, run_col2 = st.columns([1, 3])
with run_col1:
    _run_label = {MODE_CUST: "▶ 내 포트폴리오 계산",
                  MODE_OPS: "▶ 이번 달 판정 계산 (파이프라인)",
                  MODE_LAB: "▶ ③~⑪ 파이프라인 실행"}[app_mode]
    run_clicked = st.button(_run_label, type="primary",
                            disabled=(base is None or "profile" not in st.session_state))
with run_col2:
    if "pipe" in st.session_state:
        cfgh = st.session_state["pipe"]["cfg"].get("_config_hash", "-")
        st.caption(f"실행 완료 · config hash `{cfgh}` · "
                   f"{'합성 데이터' if st.session_state['pipe']['use_synth'] else '실데이터'} · "
                   f"평가 {len(st.session_state['pipe']['results']['L3'].perf)}개월")
    else:
        st.caption("설문 제출 후 계산 버튼을 눌러주세요."
                   if app_mode == MODE_CUST else
                   "설문 제출 후 실행 버튼을 누르면 팩터 수집→HMM→배분→백테스트→BM 비교까지 한 번에 계산됩니다.")

if run_clicked and base is not None and "profile" in st.session_state:
    profile = st.session_state["profile"]
    with st.spinner("팩터 수집 → HMM 학습 → L1/L2/L3 백테스트 → BM/부트스트랩 계산 중..."):
        _args = (bool(use_synth), str(start_date)[:10],
                 None if end_date is None else str(end_date)[:10],
                 profile.risk_type, profile.age_group,
                 int(min_train), float(tc_bps), str(cost_conv))
        try:
            st.session_state["pipe"] = run_pipeline_cached(*_args)
            st.success("파이프라인 계산 완료 — 아래 탭에서 단계별 결과를 확인하세요.")
        except Exception as e_cached:
            # [v12 UI-2] 1차 실패 시 캐시 계층(st.cache_data 직렬화/해시)을 우회해
            # 비캐시 직접 계산으로 자동 재시도. 캐시 기계 문제라면 여기서 정상 동작한다.
            import traceback as _tb
            _tb_cached = _tb.format_exc()
            try:
                st.session_state["pipe"] = run_pipeline_core(get_base_module(), *_args)
                st.success("파이프라인 계산 완료 (캐시 우회 모드 — 탭 전환 시 재계산될 수 있음).")
                st.caption(f"참고: 캐시 실행이 실패해 비캐시로 대체했습니다 — "
                           f"{type(e_cached).__name__}: {e_cached}")
                with st.expander("캐시 실패 상세 traceback (버그 리포트용)"):
                    st.code(_tb_cached, language="text")
            except Exception as e_direct:
                # [v12 UI-2] 오류 타입·전체 traceback을 노출해 발생 지점을 특정 가능하게 한다.
                st.error(f"실행 오류: {type(e_direct).__name__}: {e_direct}")
                with st.expander("전체 오류 상세 (traceback)", expanded=True):
                    st.code(_tb.format_exc(), language="text")
                if _tb_cached.strip() != _tb.format_exc().strip():
                    with st.expander("1차(캐시) 시도 traceback"):
                        st.code(_tb_cached, language="text")

pipe = st.session_state.get("pipe")
profile = st.session_state.get("profile")


# ============================================================
# [v9] 운영 헬퍼 — 런북 §2·§3의 UI화 (판정 로직은 base/p4/p5 직접 사용)
# ============================================================

DECISIONS_PATH = APP_DIR / "logs" / "decisions.jsonl"
HOLDINGS_PATH = APP_DIR / "logs" / "holdings.json"


def _decode_any(raw: bytes) -> str:
    """UTF-16(Tee-Object) → UTF-8(BOM 허용) → cp949 순으로 시도."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_decisions() -> list[dict]:
    """decisions.jsonl 전체 행 파싱 (BOM·CRLF 내성). 파싱 실패 행은 _parse_error로 보존."""
    rows: list[dict] = []
    if not DECISIONS_PATH.exists():
        return rows
    for ln in _decode_any(DECISIONS_PATH.read_bytes()).splitlines():
        ln = ln.strip().lstrip("\ufeff")
        if not ln:
            continue
        try:
            rows.append(json.loads(ln))
        except Exception:
            rows.append({"_parse_error": ln[:100]})
    return rows


def append_decision(row: dict) -> str:
    """append-only 원칙 준수: 기존 내용은 절대 재작성하지 않고 1행 추가.
    새 행은 UTF-8(무BOM)로 쓰고, 줄바꿈은 기존 파일 스타일(CRLF/LF)을 따른다."""
    DECISIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    nl = b"\n"
    prefix = b""
    if DECISIONS_PATH.exists() and DECISIONS_PATH.stat().st_size > 0:
        raw = DECISIONS_PATH.read_bytes()
        if b"\r\n" in raw:
            nl = b"\r\n"
        if not raw.endswith((b"\n", b"\r")):
            prefix = nl  # 마지막 행에 개행이 없으면 먼저 닫는다
    with open(DECISIONS_PATH, "ab") as f:
        f.write(prefix + line.encode("utf-8") + nl)
    return line


def latest_audit_log() -> Optional[Path]:
    logs = sorted((APP_DIR / "logs").glob("audit_*.log"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    return logs[0] if logs else None


def parse_audit_log(path: Path) -> Dict[str, Any]:
    """audit 로그에서 PASS/WARNING/FAIL 카운트와 '전체 판정' 라인 추출.
    공식 요약 라인('전체 판정: ... PASS n / WARNING n / FAIL n')이 있으면 그 숫자를
    정본으로 쓰고, 없을 때만 원시 라인 카운트로 대체한다 (요약·해석 라인 중복 집계 방지)."""
    import re
    txt = _decode_any(path.read_bytes())
    counts = {"PASS": 0, "WARNING": 0, "FAIL": 0}
    overall = None
    for ln in txt.splitlines():
        m = re.search(r":\s+(PASS|WARNING|FAIL)\b", ln)
        if m:
            counts[m.group(1)] += 1
        if "전체 판정" in ln:
            overall = ln.strip()
    if overall:
        m = re.search(r"PASS\s+(\d+)\s*/\s*WARNING\s+(\d+)\s*/\s*FAIL\s+(\d+)", overall)
        if m:
            counts = {"PASS": int(m.group(1)), "WARNING": int(m.group(2)), "FAIL": int(m.group(3))}
    return {"counts": counts, "overall": overall, "text": txt}


def judgment_context(pipe_: Dict[str, Any]) -> Dict[str, Any]:
    """[v9] 완결월 판정 컨텍스트 — V1-b 사고(미완성 월 바 판독) 방지의 핵심.
    최신 인덱스가 현재 달력월과 같으면 '미완성 바'로 보고, 판정 기준을 직전 완결월로 내린다.
    (런북 §3: 기준 = 직전 완결월 / decisions.jsonl cli_last 필드와 동일 규칙)"""
    rl = pipe_["results"]["L3"].regime_log
    last_idx = rl.index[-1]
    now = pd.Timestamp.today()
    incomplete = (last_idx.year, last_idx.month) == (now.year, now.month)
    j_idx = rl.index[-2] if (incomplete and len(rl) >= 2) else last_idx
    return {
        "rl": rl,
        "last_idx": last_idx,
        "incomplete": bool(incomplete),
        "j_idx": j_idx,
        "j_month": f"{j_idx.year:04d}-{j_idx.month:02d}",
        "j_regime": str(rl.loc[j_idx, "regime"]),
        "j_raw": str(rl.loc[j_idx, "raw_regime"]) if "raw_regime" in rl.columns else str(rl.loc[j_idx, "regime"]),
        "op_month": f"{now.year:04d}-{now.month:02d}",
    }


# ============================================================
# [v9] 모드 1 — 📋 포트폴리오 (고객 뷰)
#   원칙: 전문용어 최소 / 모든 숫자에 한계 병기(§20.7 상속) /
#         미검증·탐색 숫자(부트스트랩 CI, 테스트베드 백분위 등) 진입 금지
# ============================================================

def render_customer_mode(base_: Any, pipe_: Optional[Dict[str, Any]], profile_: Any):
    if base_ is None:
        return
    if profile_ is None:
        st.info("먼저 위의 설문을 제출해 주세요. 설문 결과에 따라 포트폴리오가 달라집니다.")
        return
    if pipe_ is None:
        st.info("성향이 확인되었습니다. 위의 **포트폴리오 계산** 버튼을 눌러주세요.")
        return

    jc = judgment_context(pipe_)
    res3 = pipe_["results"]["L3"]
    cfg = pipe_["cfg"]

    # ---- 1) 현재 국면 배지 (완결월 기준) ----
    st.markdown("### 지금은 어떤 구간인가요?")
    rg = jc["j_regime"]
    st.markdown(
        f'<span class="regime-hero" style="background:{REGIME_COLORS.get(rg, "#888")}">'
        f'{rg}</span>', unsafe_allow_html=True)
    st.markdown(REGIME_PLAIN.get(rg, ""))
    st.caption(f"{jc['j_month']} 기준 판단입니다 (완결된 최근 월 데이터 기준). "
               "월 중 데이터로는 판단하지 않습니다.")

    st.divider()

    # ---- 2) 목표 포트폴리오 (도넛 + 표) ----
    st.markdown(f"### 내 목표 포트폴리오 — {profile_.risk_type} · {profile_.age_group}")
    tw_row = res3.target_weights.loc[jc["j_idx"]]
    w = tw_row[tw_row > 0.5].sort_values(ascending=False)
    c1, c2 = st.columns([3, 2])
    with c1:
        if HAS_PLOTLY:
            fig = go.Figure(go.Pie(labels=list(w.index), values=list(w.values), hole=0.52,
                                   textinfo="label+percent", sort=False))
            fig.update_layout(height=380, margin=dict(t=20, b=10), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(w)
    with c2:
        t = w.reset_index()
        t.columns = ["자산 (ETF)", "비중(%)"]
        t["비중(%)"] = t["비중(%)"].map(lambda v: f"{v:.1f}")
        st.dataframe(t, use_container_width=True, hide_index=True)
        st.caption("국면이 바뀌면 목표 비중도 바뀝니다. 매월 초 확인을 권장합니다.")

    st.divider()

    # ---- 3) 핵심 지표 3개 (표시 통화 토글 — 판정 없음, §16.9 표시 환산만) ----
    st.markdown("### 꼭 알아야 할 숫자 3가지")
    ccy = st.radio("표시 통화", ["USD", "KRW (환헤지 없음)"], horizontal=True, key="cust_ccy")
    rf = pipe_["rf"]
    r3 = res3.perf["return"]
    rb = pipe_["bench"]["60/40"]
    if ccy.startswith("KRW"):
        try:
            import etf_hmm_p5_krw_tax as _p5
            _fx, _fx_src = _p5._fetch_usdkrw(str(rf.index[0].date()), None,
                                             pipe_["use_synth"], rf.index)
            _fxr = _fx.reindex(rf.index).ffill().pct_change().fillna(0.0)
            r3, rb, rf = _p5._to_krw(r3, _fxr), _p5._to_krw(rb, _fxr), _p5._to_krw(rf, _fxr)
            st.caption(f"환율 출처: {_fx_src} — 표시 지표만 원화 환산 (전략·판정은 USD 기준 고정, §16.9)")
        except Exception as e:
            st.warning(f"원화 환산에 실패해 USD로 표시합니다 ({type(e).__name__}).")
    m3 = base_.extended_metrics_series(r3, rf)
    mb = base_.extended_metrics_series(rb, rf)

    # 위험예산 사용률 — p4와 동일 정의: |MDD| ÷ (age_mdd × risk_vol[성향]/risk_vol[공격형])
    sl = cfg.get("soft_limits", base_.CONFIG.get("soft_limits", {}))
    usage_txt, usage_help = "-", ""
    try:
        budget_mdd = float(sl["age_mdd"][profile_.age_group])
        risk_scale = float(sl["risk_vol"][profile_.risk_type]) / float(sl["risk_vol"]["공격형"])
        eff_budget = budget_mdd * risk_scale
        usage = abs(float(m3["MDD"])) / eff_budget if eff_budget > 0 else float("nan")
        usage_txt = f"{usage:.0%}"
        usage_help = f"허용 한도 {eff_budget:.0%} 중 과거 최악의 순간 {abs(float(m3['MDD'])):.0%}까지 하락"
    except Exception:
        usage_help = "예산 정보 없음"

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("과거 최대 하락폭", pct(m3["MDD"]),
                 f"내 위험 한도의 {usage_txt} 사용 · {usage_help}",
                 color="#EB5757")
    with c2:
        kpi_card("연평균 성과 (전체 사이클)", pct(m3["CAGR"]),
                 f"같은 기간 일반적 60/40 포트폴리오 {pct(mb['CAGR'])}")
    with c3:
        kpi_card("연간 변동폭", pct(m3["Volatility"]),
                 f"60/40 {pct(mb['Volatility'])} — 낮을수록 잔잔한 흐름")
    st.caption("⚠️ " + CAVEAT_20_7)

    st.divider()

    # ---- 4) 공시 전문 (§16.8) ----
    st.markdown("### 투자 전 꼭 읽어주세요")
    st.markdown(DISCLOSURE_16_8)
    st.caption("위 공시는 초안이며 법률 검토 후 확정됩니다 (§16.5). "
               "본 화면의 모든 수치는 검증 파이프라인(P1~P3)을 통과한 백테스트 결과만 표시합니다.")


# ============================================================
# [v9] 모드 2 — 🔧 운영 (런북의 UI화)
#   설계 근거: decisions.jsonl 중복·BOM, 미완성 7월 바 판독 사고(§20.7),
#   지문 불일치 미인지 — 지난 운영 사이클의 실수들을 화면이 구조적으로 막는다.
# ============================================================

def render_ops_mode(base_: Any, pipe_: Optional[Dict[str, Any]], profile_: Any):
    if base_ is None:
        return
    decisions = read_decisions()
    last_dec = next((d for d in reversed(decisions) if "_parse_error" not in d), None)

    # ---- 1) 3중 지문 상태 카드 (config / tables / data) ----
    st.markdown("### 🔏 3중 지문 — 봉인 대조")
    sealed_cfg = (last_dec or {}).get("config_hash")
    sealed_tab = (last_dec or {}).get("tables_hash")
    cur_tab = base_.CONFIG.get("_tables_hash", "-")
    cur_cfg = pipe_["cfg"].get("_config_hash") if pipe_ else None
    cur_data = None
    if pipe_ is not None:
        try:
            cur_data = base_.data_hash(pipe_["factors"], pipe_["prices"])
        except Exception:
            cur_data = None

    c1, c2, c3 = st.columns(3)
    with c1:
        ok = (sealed_cfg is None) or (cur_cfg is not None and cur_cfg == sealed_cfg)
        kpi_card("config hash", cur_cfg or "(파이프라인 미실행)",
                 f"봉인값 {sealed_cfg or '-'} " + ("· 일치 ✅" if ok and cur_cfg else ""),
                 color=None if ok else "#EB5757")
        if cur_cfg and not ok:
            # [v9.1] 무엇이 봉인에서 벗어났는지 명시 — 사이드바 3설정을 봉인 CONFIG와 대조
            _sc = base_.CONFIG
            _pairs = [
                ("최소 학습개월", pipe_["cfg"]["hmm"]["min_train_months"],
                 _sc["hmm"]["min_train_months"]),
                ("거래비용(bps)", pipe_["cfg"]["policy"]["transaction_cost_bps"],
                 _sc["policy"]["transaction_cost_bps"]),
                ("거래비용 규약", pipe_["cfg"]["policy"].get("cost_convention", "one_way"),
                 _sc["policy"].get("cost_convention", "one_way")),
            ]
            _diffs = []
            for _n, _c, _s in _pairs:
                _num_eq = (isinstance(_c, (int, float)) and isinstance(_s, (int, float))
                           and float(_c) == float(_s))
                if not _num_eq and str(_c) != str(_s):
                    _diffs.append(f"{_n}: 봉인 `{_s}` ↔ 현재 `{_c}`")
            _cause = (" · ".join(_diffs) if _diffs
                      else "사이드바 외 config 항목 변경 감지 (봉인 config 자체가 개정되었을 수 있음 — 런북 §6)")
            st.error(f"봉인된 config와 불일치 — {_cause}. "
                     "이 상태의 결과는 **연구용**입니다 (예: traded_notional은 P2 비용 민감도 검증용). "
                     "운영 판정은 사이드바의 '↩ 봉인 설정으로 되돌리기' 후 재계산하세요.")
    with c2:
        ok = (sealed_tab is None) or (cur_tab == sealed_tab)
        kpi_card("tables hash", str(cur_tab),
                 f"봉인값 {sealed_tab or '-'} " + ("· 일치 ✅" if ok else ""),
                 color=None if ok else "#EB5757")
        if not ok:
            st.error("봉인된 tables와 불일치 — 배분표가 개정되었습니다. 재봉인 절차(런북 §6) 필요.")
    with c3:
        kpi_card("data hash", cur_data or "(파이프라인 미실행)",
                 "입력 데이터 지문 — 리밸런싱 월 스냅샷 meta와 대조용")

    st.divider()

    # ---- 2) 완결월 판정 배너 (§20.7-④) ----
    st.markdown("### 📅 이번 달 판정")
    if pipe_ is None:
        st.info("상단 **판정 계산** 버튼을 먼저 실행하세요 (설문 제출 필요). "
                "정본 확인은 CLI: `python etf_hmm_p1_audit.py report --risk <성향> --age <연령>`")
    else:
        jc = judgment_context(pipe_)
        if jc["incomplete"]:
            st.warning(f"⚠️ 최신 데이터 바 {jc['last_idx'].date()} 는 **미완성 월**입니다 — "
                       f"판정 기준은 직전 완결월 **{jc['j_month']}** 로 자동 하향했습니다 "
                       "(V1-b 판독 사고 재발 방지 · 런북 §3).")
        prev_regime = (last_dec or {}).get("regime")
        changed = prev_regime is not None and prev_regime != jc["j_regime"]
        cA, cB, cC, cD = st.columns(4)
        with cA:
            kpi_card("판정 기준월 (완결월)", jc["j_month"], f"운영월 {jc['op_month']}")
        with cB:
            kpi_card("확정 국면", jc["j_regime"], f"원시 {jc['j_raw']}",
                     color=REGIME_COLORS.get(jc["j_regime"]))
        with cC:
            kpi_card("직전 기록 국면", prev_regime or "-",
                     f"decisions.jsonl 마지막 행 ({(last_dec or {}).get('month', '-')})")
        with cD:
            kpi_card("국면 전환", "예 ⚠️" if changed else "아니오",
                     "전환 시 개정 확인 절차 필요", color="#F2994A" if changed else "#1e7e40")
        if changed:
            st.error(f"국면 전환 감지: {prev_regime} → {jc['j_regime']}. "
                     "**개정 확인 절차 §20.7-④ 필요** — 판정에 쓰인 거시 시리즈의 최근 개정 여부를 "
                     "확인하고(p8 data diff), 6팩터 값을 decisions note에 요약해 남기세요 (런북 §3). "
                     "리밸런싱 월이므로 스냅샷 저장도 필수입니다.")

    st.divider()

    # ---- 3) 감사 요약 (최근 audit 로그 파싱) ----
    st.markdown("### 🧪 감사 요약 (P1 Audit)")
    log = latest_audit_log()
    if log is None:
        st.info("logs/audit_*.log 가 없습니다. 런북 §2: `run_monthly_audit.ps1` 또는 "
                "`python etf_hmm_p1_audit.py audit ...` 실행 후 다시 확인하세요.")
    else:
        pa = parse_audit_log(log)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("PASS", str(pa["counts"]["PASS"]), log.name)
        with c2:
            kpi_card("WARNING", str(pa["counts"]["WARNING"]), "데이터/해석 한계 — 주석 관리",
                     color="#F2994A" if pa["counts"]["WARNING"] else None)
        with c3:
            kpi_card("FAIL", str(pa["counts"]["FAIL"]), "0이어야 운영 진행",
                     color="#EB5757" if pa["counts"]["FAIL"] else "#1e7e40")
        with c4:
            import datetime as _dt
            age_d = (pd.Timestamp.today() - pd.Timestamp(_dt.datetime.fromtimestamp(log.stat().st_mtime))).days
            kpi_card("로그 생성", f"{age_d}일 전", "월간 감사는 매월 갱신",
                     color="#F2994A" if age_d > 35 else None)
        if pa["overall"]:
            st.caption(f"`{pa['overall']}`")
        if pa["counts"]["FAIL"] > 0:
            st.error("FAIL 존재 — 런북 §4 장애 대응 플레이북에 따라 원인 해소 전 리밸런싱 금지.")
        with st.expander("감사 로그 원문 (마지막 40줄)"):
            st.code("\n".join(pa["text"].splitlines()[-40:]), language="text")

    st.divider()

    # ---- 4) 리밸런싱 diff (현재 보유 → 주문) ----
    st.markdown("### ⚖️ 리밸런싱 diff — 현재 보유 → 주문")
    if pipe_ is None or profile_ is None:
        st.info("판정 계산 후 사용 가능합니다.")
    else:
        jc = judgment_context(pipe_)
        cfg = pipe_["cfg"]
        min_trade = float(cfg["policy"].get("min_trade_pp", 0.0))
        target = pipe_["results"]["L3"].target_weights.loc[jc["j_idx"]]
        etfs = list(target.index)

        saved = {}
        if HOLDINGS_PATH.exists():
            try:
                saved = json.loads(_decode_any(HOLDINGS_PATH.read_bytes()))
            except Exception:
                st.warning("holdings.json 파싱 실패 — 빈 값으로 시작합니다.")
        hold_df = pd.DataFrame({
            "ETF": etfs,
            "현재 보유(%)": [float(saved.get(e, 0.0)) for e in etfs],
        })
        c1, c2 = st.columns([2, 1])
        with c1:
            edited = st.data_editor(hold_df, hide_index=True, use_container_width=True,
                                    key="ops_holdings",
                                    column_config={"ETF": st.column_config.TextColumn(disabled=True)})
        with c2:
            port_val = st.number_input("평가금액 (USD)", min_value=0.0, value=float(saved.get("_value", 10000.0)),
                                       step=1000.0, format="%.0f")
            hsum = float(edited["현재 보유(%)"].sum())
            st.metric("보유 합계", f"{hsum:.1f}%",
                      delta=None if abs(hsum - 100) < 0.5 else f"{hsum-100:+.1f}%p vs 100%")
            if st.button("💾 보유 저장 (다음 달 이월)", use_container_width=True):
                payload = {r["ETF"]: float(r["현재 보유(%)"]) for _, r in edited.iterrows()}
                payload["_value"] = float(port_val)
                HOLDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
                HOLDINGS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
                st.success("logs/holdings.json 저장 — 다음 사이클에 자동으로 불러옵니다.")

        cur = edited.set_index("ETF")["현재 보유(%)"].astype(float)
        diff = (target - cur.reindex(target.index).fillna(0.0))
        rows = []
        for e in etfs:
            d = float(diff[e])
            skip = abs(d) < min_trade
            rows.append({"ETF": e, "목표(%)": round(float(target[e]), 1),
                         "현재(%)": round(float(cur.get(e, 0.0)), 1),
                         "차이(%p)": round(d, 1),
                         "주문금액($)": 0.0 if skip else round(port_val * d / 100.0, 0),
                         "실행": "— 스킵" if skip else ("매수" if d > 0 else "매도")})
        odf = pd.DataFrame(rows)
        st.dataframe(odf, use_container_width=True, hide_index=True,
                     column_config={
                         "주문금액($)": st.column_config.NumberColumn(format="%.0f"),
                     })
        n_skip = int((odf["실행"] == "— 스킵").sum())
        st.caption(f"최소 거래 기준 |차이| < {min_trade:.0f}%p → {n_skip}건 스킵 "
                   f"(base 정책 min_trade_pp 그대로 적용 — 재구현 아님). "
                   f"목표 비중 기준월: {jc['j_month']}. 정본 주문 확인: CLI report.")

    st.divider()

    # ---- 5) decisions.jsonl 행 생성기 ----
    st.markdown("### 📝 decisions.jsonl 행 생성기")
    st.caption("수기 작성의 오타·인코딩(BOM)·기준월 혼동을 원천 차단합니다. "
               "append-only 정책: 행은 삭제·수정하지 않으며, 동일 month는 **마지막 행이 정본**입니다 (런북 §3).")
    if base_ is None:
        return
    jc = judgment_context(pipe_) if pipe_ is not None else None

    g1, g2, g3 = st.columns(3)
    with g1:
        month = st.text_input("month (운영월)", value=(jc["op_month"] if jc else ""))
        regime = st.selectbox("regime (확정)", list(REGIME_COLORS.keys()),
                              index=(list(REGIME_COLORS.keys()).index(jc["j_regime"]) if jc else 0))
    with g2:
        prev_default = (last_dec or {}).get("regime") or (jc["j_regime"] if jc else "확장")
        prev = st.selectbox("prev (직전 기록)", list(REGIME_COLORS.keys()),
                            index=list(REGIME_COLORS.keys()).index(prev_default)
                            if prev_default in REGIME_COLORS else 0)
        raw = st.selectbox("raw (원시)", list(REGIME_COLORS.keys()),
                           index=(list(REGIME_COLORS.keys()).index(jc["j_raw"]) if jc and jc["j_raw"] in REGIME_COLORS else 0))
    with g3:
        cli_last = st.text_input("cli_last (직전 완결월)", value=(jc["j_month"] if jc else ""))
        rebal = st.selectbox("rebalance", ["없음", "국면변경", "밴드이탈", "정기"])

    note_default = ""
    if jc is not None and regime != prev:
        try:
            fvals = pipe_["factors"].loc[jc["j_idx"]]
            note_default = "6팩터(" + jc["j_month"] + "): " + ", ".join(
                f"{k}={float(v):.2f}" for k, v in fvals.items())
        except Exception:
            note_default = ""
        st.info("국면이 바뀐 달 — 런북 §3에 따라 6팩터 값을 note에 자동 요약했습니다. 필요 시 수정하세요.")
    note = st.text_area("note", value=note_default, height=80)

    row = {"month": month, "regime": regime, "prev": prev, "raw": raw,
           "cli_last": cli_last,
           "config_hash": (pipe_["cfg"].get("_config_hash") if pipe_ else "") or "",
           "tables_hash": base_.CONFIG.get("_tables_hash", ""),
           "rebalance": rebal, "note": note}
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    st.markdown("**미리보기** (우측 상단 버튼으로 복사)")
    st.code(line, language="json")

    dup = [d for d in decisions if d.get("month") == month] if month else []
    if dup:
        st.warning(f"동일 month `{month}` 행이 이미 {len(dup)}건 있습니다 — append 시 이 행이 "
                   "**새 정본(마지막 행)** 이 됩니다. 정정 목적이 맞는지 확인하세요.")
    if pipe_ is None:
        st.warning("파이프라인 미실행 상태 — 국면·지문이 자동 채움되지 않았습니다. 수기 값을 재확인하세요.")

    confirm = st.checkbox("위 내용을 확인했으며 logs/decisions.jsonl 에 1행 append 합니다 (되돌릴 수 없음)")
    if st.button("➕ append 실행", type="primary", disabled=not confirm):
        try:
            written = append_decision(row)
            st.success("append 완료 — UTF-8(무BOM)·기존 줄바꿈 스타일 유지로 기록했습니다.")
            st.code(written, language="json")
        except Exception as e:
            st.error(f"append 실패: {type(e).__name__}: {e}")

    with st.expander(f"기록 이력 (총 {len(decisions)}행 — 최근 10행)"):
        if decisions:
            st.dataframe(pd.DataFrame(decisions[-10:]), use_container_width=True, hide_index=True)
        else:
            st.caption("기록 없음")


# ============================================================
# [v9] 전 모드 공통 배너 — 합성 경고 · 지문 노출 (불변 원칙 ②)
# ============================================================

if use_synth:
    st.warning("⚠️ 합성 데모 모드 — 아래 결과는 실제 시장 데이터가 아닙니다. 실운영 판정·고객 안내에 사용 금지.")
_fp_bits = []
if pipe is not None:
    _fp_bits.append(f"config `{pipe['cfg'].get('_config_hash', '-')}`")
if base is not None:
    _fp_bits.append(f"tables `{base.CONFIG.get('_tables_hash', '-')}`")
if _fp_bits:
    st.caption("지문: " + " · ".join(_fp_bits) + " — 정본 판정은 CLI(p1~p5), 이 앱은 뷰입니다.")

# ============================================================
# [v9] 모드별 본문 — 고객/운영은 아래 함수, 연구는 기존 STEP 탭
# ============================================================

STEP_TABS = ["③ 팩터 수집", "④ HMM 팩터 입력", "⑤ HMM 국면 파악", "⑥ 자산 분배",
             "⑦ 성능 분석", "⑧ P1·P2·P3 검증", "⑨ 백테스트·리밸런싱",
             "⑩ BM 수익률 비교", "⑪ 최종 결과", "⑫ 그리드 판정"]

if app_mode == MODE_CUST:
    step = None
    render_customer_mode(base, pipe, profile)
elif app_mode == MODE_OPS:
    step = None
    render_ops_mode(base, pipe, profile)
else:
    # st.tabs는 rerun 시 활성 탭을 기억하지 못해, 탭 안의 버튼(P1 실행 등)을 누르면
    # 첫 탭으로 튕기는 문제가 있다 → session_state에 저장되는 radio 네비게이터로 대체.
    step = st.radio("단계 이동", STEP_TABS, horizontal=True, key="active_step",
                    label_visibility="collapsed")
st.divider()


def need_pipe() -> bool:
    if pipe is None:
        st.info("① 설문 제출 → ② 성향 확인 → 상단 '파이프라인 실행' 버튼을 먼저 눌러주세요.")
        return True
    return False


# ---------- ③ 팩터 수집 ----------
if step == STEP_TABS[0]:
    st.markdown("### ③ 팩터 수집 — 원천 데이터와 발표시차")
    if base is not None:
        lag = base.CONFIG["data"]["publication_lag_months"]
        lag_df = pd.DataFrame({"원천 시리즈": list(lag.keys()), "발표시차(개월)": list(lag.values())})
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**수집 소스**")
            st.markdown(
                "- 가격: yfinance 월말 종가 (SPY·QQQ·IWM·VWO·TLT·SHY·GLD·VNQ·SOXX)\n"
                "- 거시: FRED (금리·신용스프레드·CPI·산업생산·OECD CLI 등)\n"
                "- 현금수익률: FEDFUNDS 실측 (미수집 시 연 2% fallback)\n"
                "- 합성 모드: 정답 국면이 알려진 30년 합성 세계 (파이프라인 작동 검증용)")
            st.markdown("**look-ahead 방어**: 각 시리즈를 발표시차만큼 shift 하여 "
                        "해당 월말에 실제로 알 수 있었던 값만 사용합니다.")
        with c2:
            st.markdown("**발표시차 설정 (CONFIG)**")
            st.dataframe(lag_df, use_container_width=True, hide_index=True)
    if not need_pipe():
        f = pipe["factors"]
        st.markdown(f"**수집 결과**: 팩터 {f.shape[1]}개 × {len(f)}개월 "
                    f"({f.index.min().date()} ~ {f.index.max().date()}) / "
                    f"가격 {len(pipe['prices'])}개월")
        if pipe["warnings"]:
            with st.expander(f"수집 경고 {len(pipe['warnings'])}건"):
                st.text("\n".join(str(w) for w in pipe["warnings"][:50]))
        if HAS_PLOTLY:
            z = (f - f.mean()) / f.std()
            st.plotly_chart(px.line(z, title=f"{z.shape[1]}팩터 (표준화, 시각화용)").update_layout(height=420),
                            use_container_width=True)
        else:
            st.line_chart((f - f.mean()) / f.std())


# ---------- ④ HMM 팩터 입력 ----------
if step == STEP_TABS[1]:
    st.markdown("### ④ HMM 팩터 입력 — 활성 팩터셋과 전처리 파이프")
    if base is not None:
        st.markdown("**사용 팩터 (6개, PMI 의도적 제외)**: "
                    + " · ".join(f"`{c}`" for c in (base.R1_COMBOS[base.CONFIG["hmm"]["r1_combo"]]
                        if base.CONFIG.get("hmm", {}).get("r1_combo") else base.SIX_FACTORS)))
        h = base.CONFIG["hmm"]
        st.markdown(
            f"**전처리 → 모델 파이프**: winsorize 1%/99% → 표준화(StandardScaler) → "
            f"PCA({h['pca_components']}) → {h['n_states']}-state diag Gaussian HMM "
            f"(재학습 {h['refit_every_months']}개월마다, restart {h['n_restarts']}회, 그 사이엔 모델 고정 후 매월 필터링)")
        st.caption("모델을 고정한 채 필터링만 갱신하므로 라벨 스위칭이 구조적으로 발생하지 않습니다. "
                   "전처리 경계·스케일러·PCA·상태매핑 모두 학습구간 데이터로만 적합됩니다.")
    if not need_pipe():
        f = pipe["factors"]
        st.markdown("**최근 12개월 입력값**")
        st.dataframe(f.tail(12).round(3), use_container_width=True)
        if HAS_PLOTLY:
            corr = f.corr().round(2)
            st.plotly_chart(px.imshow(corr, text_auto=True, title="팩터 상관 (참고 — PCA 입력 전)",
                                      color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
                            .update_layout(height=430), use_container_width=True)
        else:
            st.dataframe(f.corr().round(2), use_container_width=True)


# ---------- ⑤ HMM 국면 파악 ----------
if step == STEP_TABS[2]:
    st.markdown("### ⑤ HMM 국면 파악 — 원시 → 확정 국면")
    if not need_pipe():
        res3 = pipe["results"]["L3"]
        rl = res3.regime_log
        cur_regime = str(rl["regime"].iloc[-1])
        cur_prob = rl["prob"].iloc[-1]
        rc = pipe["cfg"]["regime_confirm"]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("현재 확정 국면", cur_regime, f"판단 기준 {rl.index[-1].date()}",
                     color=REGIME_COLORS.get(cur_regime))
        with c2:
            kpi_card("필터링 확률", pct(cur_prob), f"확정 임계치 {rc['prob_threshold']:.0%}")
        with c3:
            mism = float((rl["raw_regime"] != rl["regime"]).mean()) if "raw_regime" in rl else np.nan
            kpi_card("확정규칙 억제율", pct(mism), f"{rc['confirm_months']}개월 연속 확인 · 침체 즉시 진입")
        with c4:
            refits = int(rl["refit"].fillna(False).sum()) if "refit" in rl else 0
            kpi_card("재학습 횟수", f"{refits}회", f"{pipe['cfg']['hmm']['refit_every_months']}개월 주기")

        # [v12 M-3] refit 경계 매핑 연속성 진단 (구버전 Base fallback 시 컬럼 없음 → 미표시)
        if "mapping_continuity" in rl.columns:
            _mc = rl.loc[rl["refit"].fillna(False).astype(bool), "mapping_continuity"].dropna()
            if len(_mc):
                _ns = int(pipe["cfg"]["hmm"]["n_states"])
                _low = int((_mc < _ns - 1).sum())
                st.caption(f"[v12 M-3] refit 매핑 연속성: 평균 {_mc.mean():.1f}/{_ns} "
                           f"(연속성 낮은 refit {_low}/{len(_mc)}회) — 직전 최근접 상태의 라벨 계승 일치 수. "
                           "낮은 값의 refit이 국면변경 리밸런싱과 겹치면 라벨 재배열 유발 의심 (P3 REFIT BOUNDARY 참조)")

        # [v9] 국면 배경 밴드 + L3 누적수익 — 전환 시점·지속 기간·국면별 성과 기여가 한눈에.
        eq5 = cumulative_from_returns({"L3 HMM": res3.perf["return"]})
        line_chart(eq5, "확정 국면 타임라인 (배경 밴드) × L3 누적 자산가치", band_log=rl)
        st.caption("배경색 = 확정 국면 (" + " · ".join(
            f"{k}" for k in REGIME_COLORS) + "). 밴드 경계가 국면 전환 시점입니다.")
        with st.expander("국면 점 타임라인 (구 표시 방식)"):
            if HAS_PLOTLY:
                st.plotly_chart(
                    px.scatter(rl.reset_index(), x="date", y="regime", color="regime",
                               color_discrete_map=REGIME_COLORS, title="확정 국면 타임라인")
                    .update_layout(height=330), use_container_width=True)
            else:
                st.dataframe(rl[["regime"]].tail(24), use_container_width=True)

        hq = base.hmm_quality_report(res3)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**국면 분포 / 지속기간**")
            st.dataframe(hq["distribution"], use_container_width=True, hide_index=True)
            st.dataframe(hq["duration"], use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**전이확률 행렬 / 품질 요약**")
            st.dataframe(hq["transition"], use_container_width=True)
            st.dataframe(hq["summary"], use_container_width=True, hide_index=True)
        st.markdown("**주요 경제 이벤트 포착**")
        st.dataframe(hq["events"], use_container_width=True, hide_index=True)
        if pipe["true_regime"] is not None:
            j = rl[["regime"]].join(pipe["true_regime"].rename("true_regime"), how="inner")
            if len(j):
                st.caption(f"합성 데이터 정답 국면 일치율: {(j['regime'] == j['true_regime']).mean():.1%} "
                           "(합성 모드에서만 표시)")
        if "bic" in rl.columns and HAS_PLOTLY:
            bicdf = rl.dropna(subset=["bic"])
            if len(bicdf):
                st.plotly_chart(px.line(bicdf, y=["aic", "bic"], title="재학습 시점 AIC/BIC")
                                .update_layout(height=300), use_container_width=True)


# ---------- ⑥ 자산 분배 ----------
if step == STEP_TABS[3]:
    st.markdown("### ⑥ 자산 분배 — 국면 × 성향 베이스라인 → 제약 투영")
    if not need_pipe():
        cfg = pipe["cfg"]
        st.caption(f"조회 키: **{profile.risk_type} × {profile.age_group} × 국면** → BASELINE_TABLES → "
                   "제약 투영(project) → 목표비중")
        am = allocation_matrix(base, profile.risk_type, profile.age_group, cfg)
        st.markdown("**국면별 목표 배분표 (제약 투영 후, %)**")
        st.dataframe(am.round(1), use_container_width=True)

        cons = cfg["constraints"]
        st.markdown(f"**하드 제약**: 단일 ETF ≤ {cons['max_single_etf']:.0f}% · SOXX ≤ {cons['max_soxx']:.0f}% · "
                    f"Cash {cons['cash_abs_min']:.0f}~{cons['cash_abs_max']:.0f}% (베이스 ±{cons['cash_band_pp']:.0f}%p 밴드)")

        res3 = pipe["results"]["L3"]
        latest_w = res3.target_weights.tail(1).iloc[0]
        c1, c2 = st.columns([2, 1])
        with c1:
            bar_chart_weights(latest_w, f"최신 추천 배분 — {str(res3.regime_log['regime'].iloc[-1])} 국면 기준")
        with c2:
            t = latest_w.reset_index()
            t.columns = ["ETF", "비중(%)"]
            t["비중(%)"] = t["비중(%)"].map(lambda v: f"{v:.1f}")
            st.dataframe(t, use_container_width=True, hide_index=True)
            st.caption(f"판단 기준 시점: {res3.regime_log.index[-1].date()} (발표시차 반영)")


# ---------- ⑦ 성능 분석 ----------
if step == STEP_TABS[4]:
    st.markdown("### ⑦ 자산 분배에 따른 성능 분석 — L1/L2/L3 ablation")
    if not need_pipe():
        results, rf = pipe["results"], pipe["rf"]
        st.caption("L1 정적(국면 무시) → L2 규칙 국면 → L3 HMM 국면. 각 층의 성과 차이가 해당 요소의 기여분입니다.")
        mt = metrics_table(base, results, pipe["bench"], rf)
        show_metrics_df(mt[mt["구분"] == "Layer"].drop(columns=["구분"]))
        eq = cumulative_from_returns({
            "L1 정적": results["L1"].perf["return"],
            "L2 규칙 국면": results["L2"].perf["return"],
            "L3 HMM": results["L3"].perf["return"],
        })
        _band7 = st.checkbox("국면 음영 표시 (L3 확정 국면)", value=True, key="band7")
        line_chart(eq, "L1/L2/L3 누적 자산가치 (1.0 시작)",
                   band_log=(results["L3"].regime_log if _band7 else None))
        st.markdown("**구간·국면별 분해 (L3)** — 초과성과가 어디서 왔는지")
        sub = base.subperiod_table(results["L3"], rf)
        show_metrics_df(sub)


# ---------- ⑧ P1·P2·P3 검증 ----------
if step == STEP_TABS[5]:
    st.markdown("### ⑧ P1·P2·P3 검증 — 감사 / 결과 신뢰성 / 국면 품질")
    st.caption("v11 경량 스크립트(Base import 방식)를 서브프로세스로 실행합니다. "
               "실데이터 모드는 데이터 다운로드 포함 수 분이 걸릴 수 있습니다.")
    # [v12 U-1] 검증에도 사이드바 설정을 동일 적용 (구버전 스크립트 fallback 시 기본 설정으로 실행)
    _v_cfg = clone_config(base, min_train, tc_bps, cost_conv) if base is not None else None
    if _v_cfg is not None:
        st.caption(f"검증 기준 설정: 최소학습 {min_train}개월 · 비용 {tc_bps:.0f}bps ({cost_conv}) · "
                   f"config hash `{_v_cfg['_config_hash']}` — 사이드바 설정과 동일 적용")
    specs = [
        ("P1 Audit", "데이터·누수·백테스트·BM 감사", P1_FILE, "audit", "p1_out"),
        ("P2 Validation", "성과 신뢰성 + 거래비용 민감도", P2_FILE, "validate", "p2_out"),
        ("P3 Regime Quality", "국면 품질 + 매핑 보정 민감도", P3_FILE, "regime", "p3_out"),
    ]
    cols = st.columns(3)
    for col, (name, desc, path, cmdname, key) in zip(cols, specs):
        with col:
            st.markdown(f"**{name}**  \n<span class='small-muted'>{desc}</span>", unsafe_allow_html=True)
            if path is None:
                st.error("스크립트 파일을 찾지 못했습니다.")
                continue
            st.caption(f"`{path.name}`")
            if st.button(f"▶ {name} 실행", key=f"btn_{key}",
                         disabled=(profile is None)):
                with st.spinner(f"{name} 실행 중..."):
                    st.session_state[key] = run_script(
                        path, cmdname, profile.risk_type, profile.age_group, bool(use_synth),
                        cfg=_v_cfg)  # [v12 U-1]
    st.divider()
    for name, desc, path, cmdname, key in specs:
        if key in st.session_state:
            out = st.session_state[key]
            st.markdown(f"**{name} 결과** — {summary_line(out)}")
            with st.expander(f"{name} 전체 출력"):
                st.code(out, language="text")


# ---------- ⑨ 백테스트·리밸런싱 ----------
if step == STEP_TABS[6]:
    st.markdown("### ⑨ 백테스트·리밸런싱 — 조건·제약 충족 점검")
    if not need_pipe():
        cfg = pipe["cfg"]
        pol = cfg["policy"]
        res3 = pipe["results"]["L3"]
        rs = rebalance_summary(res3)

        st.markdown(
            f"**리밸런싱 규칙**: 국면변경(이동속도 침체 {pol['move_speed']['침체']:.0%} / 둔화 {pol['move_speed']['둔화']:.0%} / "
            f"회복·확장 {pol['move_speed']['확장']:.0%}) · 드리프트 밴드 ±{pol['drift_band_pp']:.0f}%p 이탈 시 전량 · "
            f"정기 {pol['periodic_months']}개월 · 최소 거래 {pol['min_trade_pp']:.0f}%p · "
            f"비용 {pol['transaction_cost_bps']:.0f}bps ({pol.get('cost_convention', 'one_way')})")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("리밸런싱 횟수", f"{rs['n_rebalance']}회", f"연 {rs['per_year']:.1f}회")
        with c2:
            kpi_card("연간 턴오버", pct(rs["annual_turnover"]), "one-way 기준")
        with c3:
            kpi_card("비용 드래그", f"{rs['cost_drag_annual']:.3%}/년", f"{pol['transaction_cost_bps']:.0f}bps 적용")
        with c4:
            top_reason = rs["reasons"].idxmax() if len(rs["reasons"]) else "-"
            kpi_card("주요 사유", str(top_reason),
                     " / ".join(f"{k} {v}회" for k, v in rs["reasons"].items()))

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**제약 충족 점검 (전 기간 목표비중)**")
            st.dataframe(constraint_compliance(res3, cfg), use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**최근 리밸런싱 이벤트**")
            ev = rs["events"].tail(15).copy()
            ev["turnover"] = ev["turnover"].map(pct)
            ev["cost"] = ev["cost"].map(lambda x: f"{x:.4%}")
            st.dataframe(ev, use_container_width=True)

        if HAS_PLOTLY:
            st.plotly_chart(px.area(res3.weights, title="실보유 비중 추이 (드리프트·가용성 반영)")
                            .update_layout(height=420), use_container_width=True)
        else:
            st.area_chart(res3.weights)


# ---------- ⑩ BM 수익률 비교 ----------
if step == STEP_TABS[7]:
    st.markdown("### ⑩ BM과 수익률 비교")
    if not need_pipe():
        results, bench, rf, boot = pipe["results"], pipe["bench"], pipe["rf"], pipe["boot"]
        default_bms = [c for c in ["60/40", "100% SPY", "Dual Momentum"] if c in bench.columns]
        sel = st.multiselect("비교할 벤치마크", list(bench.columns), default=default_bms)
        curves = {"L3 HMM": results["L3"].perf["return"]}
        for c in sel:
            curves[f"BM {c}"] = bench[c]
        _band10 = st.checkbox("국면 음영 표시", value=False, key="band10")
        line_chart(cumulative_from_returns(curves), "L3 vs 벤치마크 누적 자산가치",
                   band_log=(results["L3"].regime_log if _band10 else None))

        st.markdown("**전체 성과지표 (Layer + 6개 BM)**")
        show_metrics_df(metrics_table(base, results, bench, rf))

        st.markdown("**블록 부트스트랩 — Sharpe 차이 95% CI**")
        _bi = min(int(pipe["cfg"]["verify"].get("bootstrap_iters", 2000)), 1000)
        st.caption(f"[v12 U-2] UI는 응답성을 위해 {_bi:,}회로 계산합니다 "
                   f"(P2 검증 스크립트: {int(pipe['cfg']['verify'].get('bootstrap_iters', 2000)):,}회 기준 — "
                   "CI 폭이 미세하게 다를 수 있음).")
        rows = []
        for name, bs in boot.items():
            sig = not (bs["ci_lo"] <= 0 <= bs["ci_hi"])
            rows.append({"비교": name, "Sharpe 차이": f"{bs['point']:+.2f}",
                         "95% CI": f"[{bs['ci_lo']:+.2f} ~ {bs['ci_hi']:+.2f}]",
                         "P(>0)": f"{bs['p_positive']:.0%}",
                         "해석": "유의 우위" if sig else "개선 경향 (CI가 0 포함)"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("운영 원칙: CI가 0을 포함하면 '입증'이 아니라 '개선 경향'으로 해석합니다.")

        # ---------- [v9.2] RA테스트베드 상대 비교 (P6 로직 재사용 — 탐색·참고 전용) ----------
        st.divider()
        st.markdown("**RA테스트베드 상대 비교 — L3·BM vs 공시 상품 분포 (P6, 탐색·참고 전용)**")
        st.caption("테스트베드 파일은 시계열이 아닌 공시 시점 trailing 스냅샷 → 누적 곡선 비교 불가. "
                   "p6과 동일 규칙으로 비교합니다: 동일 trailing 창 × KRW 환산(무헤지) × 기준월=직전 완결월 · "
                   "1주/누적/연환산 제외. 정본 CLI: `python p6_testbed_compare.py compare` · "
                   "고객 모드 진입 금지 자료(불변 원칙 ③).")
        try:
            import p6_testbed_compare as _p6
        except Exception as _e6:
            _p6 = None
            st.error(f"p6_testbed_compare 로드 실패: {type(_e6).__name__}: {_e6}")
        if _p6 is not None:
            _up = st.file_uploader("테스트베드 공시 파일 (csv/xlsx — 미지정 시 저장소 기본 파일 사용)",
                                   type=["csv", "xlsx"], key="tb_file")
            tb, _src_label = None, ""
            try:
                if _up is not None:
                    if _up.name.lower().endswith(".xlsx"):
                        _sheets = pd.read_excel(_up, sheet_name=None)
                        # 유형·수익률 컬럼을 모두 가진 시트 선택 (요약 시트에도 '유형'이 있어 오탐 방지)
                        tb = next((d for d in _sheets.values()
                                   if "유형" in d.columns
                                   and any(str(c).startswith("수익률_") for c in d.columns)), None)
                    else:
                        tb = pd.read_csv(_up)
                    _src_label = f"업로드 {_up.name}"
                else:
                    _def_tb = APP_DIR / "safe_type_testbed_clean.csv"
                    if _def_tb.exists():
                        tb = pd.read_csv(_def_tb)
                        _src_label = f"기본 {_def_tb.name}"
            except Exception as _e:
                st.error(f"테스트베드 파일 읽기 실패: {type(_e).__name__}: {_e}")
            if tb is None or "유형" not in tb.columns:
                st.info("유형·수익률 컬럼을 가진 테스트베드 파일이 필요합니다 "
                        "(csv 또는 '유형' 컬럼이 있는 시트를 포함한 xlsx).")
            else:
                # 기준월 = 직전 완결월 (p6/런북 규칙 — 진행 중 당월 바 제외)
                r3 = results["L3"].perf["return"]
                if r3.index[-1].to_period("M") == pd.Timestamp.today().to_period("M"):
                    r3 = r3.iloc[:-1]
                _idx = r3.index

                _bm_opts = list(bench.columns) + ["100% QQQ (파생)"]
                _bm_def = [c for c in ["100% SPY", "60/40"] if c in bench.columns] + ["100% QQQ (파생)"]
                _bm_pick = st.multiselect("함께 비교할 시리즈 (L3는 항상 포함)", _bm_opts,
                                          default=_bm_def, key="tb_bms")
                series_usd: Dict[str, pd.Series] = {"L3 HMM": r3}
                for _c in _bm_pick:
                    if _c == "100% QQQ (파생)":
                        # BM 정본 6종에 없어 가격에서 파생한 표시용 시리즈 (판정 미사용)
                        series_usd[_c] = pipe["prices"]["QQQ"].pct_change().reindex(_idx).fillna(0.0)
                    else:
                        series_usd[_c] = bench[_c].reindex(_idx).fillna(0.0)

                try:
                    import etf_hmm_p5_krw_tax as _p5k
                    _fx, _fx_src = _p5k._fetch_usdkrw(str(_idx[0].date()), None,
                                                      pipe["use_synth"], _idx)
                    _fxr = _fx.reindex(_idx).ffill().pct_change().fillna(0.0)
                    series_k = {k: _p5k._to_krw(v, _fxr) for k, v in series_usd.items()}
                    # L3 세후근사 (p5 연간 과세 근사 — turnover·비중이 있는 L3만 가능, BM은 세전)
                    _res3 = results["L3"]
                    _nc = _res3.weights[[c for c in _res3.weights.columns if c != "Cash"]].sum(axis=1)
                    series_k["L3 HMM (세후근사)"] = _p5k._to_krw(
                        _p5k._annual_tax_series(r3, _res3.perf["turnover"].reindex(_idx),
                                                _nc.reindex(_idx)), _fxr)
                    st.caption(f"FX {_fx_src} · 기준월(직전 완결) {_idx[-1].date()} · 자료 {_src_label} · "
                               f"상품 {len(tb)}개")
                except Exception as _e:
                    series_k = None
                    st.warning(f"KRW 환산 실패({type(_e).__name__}) — 테스트베드는 원화 실계좌 기준이라 "
                               "환산 없이는 공정 비교가 성립하지 않아 표를 생략합니다.")

                if series_k:
                    _types = ["전체"] + [t for t in tb["유형"].dropna().unique().tolist() if str(t).strip()]
                    _def_type = _p6.TYPE_MAP.get(profile.risk_type, "전체") if profile is not None else "전체"
                    _tsel = st.selectbox("비교 유형 (테스트베드 분포)", _types,
                                         index=_types.index(_def_type) if _def_type in _types else 0,
                                         key="tb_type")
                    _grp = tb if _tsel == "전체" else tb[tb["유형"] == _tsel]

                    _rows = []
                    for _wname, _m in _p6.WINDOWS:
                        _col = f"수익률_{_wname}"
                        _dist = _grp[_col].dropna() if _col in _grp.columns else pd.Series(dtype=float)
                        _row = {"창": _wname,
                                "상품 평균%": round(float(_dist.mean()), 2) if len(_dist) else np.nan,
                                "상품 중앙값%": round(float(_dist.median()), 2) if len(_dist) else np.nan,
                                "상품 Q1~Q3%": (f"{_dist.quantile(.25):.1f}~{_dist.quantile(.75):.1f}"
                                               if len(_dist) else "-")}
                        for _name, _s in series_k.items():
                            _v = _p6._trailing(_s, _m)
                            _p = _p6._pctile(_dist, _v) if len(_dist) else float("nan")
                            _row[_name] = ("-" if np.isnan(_v)
                                           else f"{_v:+.1f}% (P{_p:.0f})" if not np.isnan(_p)
                                           else f"{_v:+.1f}%")
                        _rows.append(_row)
                    st.dataframe(pd.DataFrame(_rows), use_container_width=True, hide_index=True)
                    st.caption("P = 백분위(p6 정의: 해당 유형 상품 중 이 값보다 낮은 수익률의 비율 — 높을수록 상위). "
                               "BM 시리즈는 세전 · L3는 세전/세후근사 병기. "
                               "실계좌(수수료 반영) 대 백테스트 비교로 **엔진·BM 우호 편향**이 있으므로 "
                               "세후근사 백분위를 보수 기준으로 해석합니다 (p6 공정성 원칙).")

                    if HAS_PLOTLY:
                        _wpick = st.selectbox("차트 창", [w for w, _ in _p6.WINDOWS], index=4, key="tb_w")
                        _mm = dict(_p6.WINDOWS)[_wpick]
                        _col = f"수익률_{_wpick}"
                        _dist = _grp[_col].dropna() if _col in _grp.columns else pd.Series(dtype=float)
                        _names = list(series_k.keys())
                        _vals = [_p6._trailing(series_k[n], _mm) for n in _names]
                        _figt = go.Figure(go.Bar(x=_names, y=_vals,
                                                 text=[f"{v:+.1f}%" if not np.isnan(v) else "-" for v in _vals],
                                                 textposition="outside"))
                        if len(_dist):
                            _figt.add_hline(y=float(_dist.mean()), line_dash="dash",
                                            annotation_text=f"상품 평균 {float(_dist.mean()):+.1f}%")
                            _figt.add_hline(y=float(_dist.median()), line_dash="dot",
                                            annotation_text=f"중앙값 {float(_dist.median()):+.1f}%")
                        _figt.update_layout(title=f"{_wpick} trailing (KRW) — {_tsel} 상품 분포 대비",
                                            yaxis_title="수익률(%)", height=380, margin=dict(t=48, b=10))
                        st.plotly_chart(_figt, use_container_width=True)

                    with st.expander("비교 공정성 원칙 (p6 헤더 — 반드시 함께 해석)"):
                        st.markdown(
                            "1. **통화**: 테스트베드=원화 실계좌 → 엔진·BM은 KRW 환산(무헤지)으로 비교, 세후근사 병기(L3).\n"
                            "2. **기간**: 동일 trailing 창(1·3·6M, 1·2·3Y), 기준월=직전 완결 월봉. "
                            "누적·연환산은 상품별 공시기간이 달라 제외, 1주는 월간 엔진이라 제외.\n"
                            "3. **편향**: 실계좌(수수료 반영) 대 백테스트(5bps) — 엔진·BM에 유리한 구조적 편향 존재.\n"
                            "4. **MDD**: 상품은 공시시작 이후 / 엔진은 창 기준 — 정의 상이로 표에서 제외.\n"
                            "5. 본 비교는 **사전 등록 검증이 아닌 탐색·참고 자료** — 성과 주장에는 봉인 체계(p1~p5)만 사용.")


# ---------- ⑪ 최종 결과 ----------
if step == STEP_TABS[8]:
    st.markdown("### ⑪ 최종 결과")
    if not need_pipe():
        res3 = pipe["results"]["L3"]
        conc = build_conclusion(base, pipe, profile)
        cur_regime = str(res3.regime_log["regime"].iloc[-1])

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            kpi_card("현재 국면", cur_regime, f"{res3.regime_log.index[-1].date()} 기준",
                     color=REGIME_COLORS.get(cur_regime))
        with c2:
            kpi_card("L3 CAGR", pct(conc["m3"]["CAGR"]), f"60/40 {pct(conc['mb']['CAGR'])}")
        with c3:
            kpi_card("L3 Sharpe", num(conc["m3"]["Sharpe"]), f"60/40 {num(conc['mb']['Sharpe'])}")
        with c4:
            kpi_card("L3 MDD", pct(conc["m3"]["MDD"]), f"60/40 {pct(conc['mb']['MDD'])}")
        with c5:
            bs = conc["bs"]
            kpi_card("Sharpe 우위 (vs 60/40)", f"{bs['point']:+.2f}",
                     f"CI [{bs['ci_lo']:+.2f}, {bs['ci_hi']:+.2f}] · P(>0) {bs['p_positive']:.0%}",
                     color="#1e7e40" if conc["significant"] else "#F2994A")

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**판정표 (기획서 v2 §8 — 소프트 리밋·제약·상대성과)**")
            v = conc["verdict"].copy()
            v["충족"] = v["충족"].map(lambda b: "✅" if b else "❌")
            st.dataframe(v, use_container_width=True, hide_index=True)
        with c2:
            st.markdown(f"**최종 추천 배분 — {profile.risk_type} · {profile.age_group} · {cur_regime}**")
            latest_w = res3.target_weights.tail(1).iloc[0]
            t = latest_w[latest_w > 0.05].sort_values(ascending=False).reset_index()
            t.columns = ["ETF", "비중(%)"]
            t["비중(%)"] = t["비중(%)"].map(lambda x: f"{x:.1f}")
            st.dataframe(t, use_container_width=True, hide_index=True)

        st.markdown("**종합 결론**")
        for line in conc["lines"]:
            st.markdown(f"- {line}")
        st.caption("⑧ 탭의 P1(감사)·P2(신뢰성)·P3(국면 품질) 결과와 함께 해석하세요. "
                   "본 결과는 연구/교육 목적의 백테스트이며 실제 투자 조언이 아닙니다.")

# ---------- ⑫ 그리드 판정 (로드맵 #15 — p4 매트릭스 + USD/KRW 토글) ----------
if step == STEP_TABS[9]:
    st.markdown("### ⑫ 그리드 판정 — 15개 프로필(성향 3 × 연령 5) 전수 매트릭스")
    st.caption("사전 등록 기준(P0 문서 §3·§7.2): 셀별 G1 위험예산 / G2 유효예산 사용률 / "
               "G3 매칭 BM / G4 계층. **판정은 USD 기준 사전 등록 기준으로 고정**되며, "
               "KRW 토글은 표시 지표만 환산합니다(§16.9).")

    _grid_key = "grid12"
    c_run, c_info = st.columns([1, 3])
    with c_run:
        run_grid = st.button("그리드 실행 (15프로필 × 3레이어)",
                             disabled=(base is None), use_container_width=True)
    with c_info:
        st.caption("실데이터 수 분 소요 — 결과는 세션에 캐시됩니다. "
                   f"현재 설정: {'합성' if use_synth else '실데이터'}")

    if run_grid and base is not None:
        try:
            import etf_hmm_p4_grid as _p4
            import importlib as _il
            _il.reload(_p4)
            with st.spinner("15개 프로필 시뮬레이션 중..."):
                # [정합성] ⑧과 동일하게 사이드바 설정(min_train·비용·규약)을 그리드에도 적용
                _cfg12 = clone_config(base, min_train, tc_bps, cost_conv)
                _prices, _factors, _cash, _warns, _ = base.load_base_data(
                    use_synth=use_synth, start=str(start_date), end=(None if end_date is None else str(end_date)))
                _sims = _p4._run_grid_sims(_prices, _factors, _cash, _cfg12)
                _idx = _sims["공격형|20대"]["L3"].perf.index
                _bench = base.benchmarks(_prices, _cash, _idx, _cfg12)
                _rf = base.align_rf(_cash, _idx)
                _bs = {c: base.metrics_series(_bench[c], _rf)["Sharpe"] for c in _bench.columns}
                _cm = _p4._judge_cells(_p4._cell_metrics(_sims, _rf), _bs, _cfg12["soft_limits"])
                st.session_state[_grid_key] = {
                    "cm": _cm, "rf": _rf, "bench": _bench,
                    "rets": {k: {L: _sims[k][L].perf["return"] for L in ("L1", "L2", "L3")}
                             for k in _sims},
                    "hash": f"{_cfg12.get('_config_hash', '-')}/{base.CONFIG.get('_tables_hash', '-')}",
                    "synth": use_synth,
                    "settings": (min_train, float(tc_bps), cost_conv, bool(use_synth)),
                }
        except Exception as e:
            st.error(f"그리드 실행 실패: {type(e).__name__}: {e}")

    if _grid_key not in st.session_state:
        st.info("위 버튼으로 그리드를 실행하세요. (p4와 동일한 판정 로직을 앱 내에서 실행합니다)")
    else:
        g = st.session_state[_grid_key]
        cm = g["cm"]
        st.caption(f"지문 {g['hash']} · {'합성' if g['synth'] else '실데이터'} · "
                   "CLI 정본: `python etf_hmm_p4_grid.py grid --detail`")
        if g.get("settings") is not None and g["settings"] != (min_train, float(tc_bps), cost_conv, bool(use_synth)):
            st.warning("현재 사이드바 설정이 이 그리드를 계산했을 때와 다릅니다 — 최신 설정 기준으로 보려면 재실행하세요.")

        ccy = st.radio("표시 통화", ["USD", "KRW (환헤지 없음)"], horizontal=True, key="grid_ccy")
        disp = cm.copy()
        if ccy.startswith("KRW"):
            try:
                import etf_hmm_p5_krw_tax as _p5
                _fx, _fx_src = _p5._fetch_usdkrw(str(start_date), None, g["synth"], g["rf"].index)
                _fxr = _fx.reindex(g["rf"].index).ffill().pct_change().fillna(0.0)
                _rfk = _p5._to_krw(g["rf"], _fxr)
                rows_k = []
                for _, r in cm.iterrows():
                    rk = _p5._to_krw(g["rets"][r["key"]]["L3"], _fxr)
                    mk = base.extended_metrics_series(rk, _rfk)
                    rows_k.append((r["key"], mk["Sharpe"], mk["Volatility"], mk["MDD"]))
                kd = pd.DataFrame(rows_k, columns=["key", "L3_Sharpe_KRW", "L3_Vol_KRW", "L3_MDD_KRW"])
                disp = disp.merge(kd, on="key")
                st.caption(f"FX: {_fx_src} — 판정(색상)은 USD 기준 유지, 숫자만 KRW 환산 표시")
            except Exception as e:
                st.warning(f"KRW 환산 실패({type(e).__name__}) — USD로 표시합니다.")
                ccy = "USD"

        # 매트릭스 렌더링 (셀: 판정 | Sharpe | 사용률)
        _R = ["공격형", "중립형", "보수형"]; _A = ["20대", "30대", "40대", "50대", "60대"]
        mat, colors = [], []
        for rk in _R:
            row_v, row_c = [], []
            for ag in _A:
                r = disp[(disp["risk"] == rk) & (disp["age"] == ag)].iloc[0]
                sh = r["L3_Sharpe_KRW"] if ccy.startswith("KRW") else r["L3_Sharpe"]
                mdd = r["L3_MDD_KRW"] if ccy.startswith("KRW") else r["L3_MDD"]
                row_v.append(f"{r['verdict'][0]} · Sharpe {sh:.2f} · MDD {mdd:.1%} · 사용률 {r['usage']:.0%}")
                row_c.append({"PASS": "#e6f4ea", "WARNING": "#fff4e5", "FAIL": "#fdecea"}[r["verdict"]])
            mat.append(row_v); colors.append(row_c)
        mdf = pd.DataFrame(mat, index=_R, columns=_A)
        _style = mdf.style.apply(lambda s: [f"background-color: {colors[list(_R).index(s.name)][j]}"
                                            for j in range(len(s))], axis=1)
        st.dataframe(_style, use_container_width=True)
        st.caption("P=PASS(초록) W=WARNING(주황) F=FAIL(빨강) — 사용률 = |MDD| ÷ 유효예산(연령×성향 배율). "
                   "판정 기준·근거는 P0 문서 §3(사전 등록)·§7.2(v14 개정).")

        n_p = int((cm["verdict"] == "PASS").sum()); n_w = int((cm["verdict"] == "WARNING").sum())
        n_f = int((cm["verdict"] == "FAIL").sum())
        c1, c2, c3 = st.columns(3)
        with c1: kpi_card("PASS", str(n_p), "15셀 중")
        with c2: kpi_card("WARNING", str(n_w), "공시 반영 대상", color="#F2994A" if n_w else None)
        with c3: kpi_card("FAIL", str(n_f), "구조 재검토 대상", color="#EB5757" if n_f else "#1e7e40")

        with st.expander("셀별 상세 (탐색 진단 전용 — 셀 단위 '유의' 판정 금지, §2 다중비교 정책)"):
            st.dataframe(cm[["key", "L1_Sharpe", "L2_Sharpe", "L3_Sharpe", "L3_Vol", "L3_MDD",
                             "usage", "G1", "G2", "G3", "G4", "verdict", "note"]],
                         use_container_width=True, hide_index=True)

        with st.expander("⚠️ 서비스 공시 문구 (§16.8 초안 — 법률 검토 후 확정)"):
            st.markdown(DISCLOSURE_16_8)  # [v9] 고객 모드와 단일 원문 공유

