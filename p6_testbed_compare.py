# -*- coding: utf-8 -*-
#
# ETF HMM Engine — P6 RA테스트베드 비교 (탐색·참고용)
#
# 목적: 코스콤 RA테스트베드 공시 데이터(safe_type_testbed_clean.csv) 대비 본 엔진(L3)의
#       위치를 유형별 분포 백분위로 확인한다.
#
# 사용법:
#   python p6_testbed_compare.py compare                  # 실데이터 (기본 40대)
#   python p6_testbed_compare.py compare --age 20대
#   python p6_testbed_compare.py compare --synth          # 동작 검증용
#
# ★ 비교 공정성 원칙 (출력에도 명시):
#   1) 통화: 테스트베드=원화 실계좌 → 본 엔진은 KRW 환산(무헤지)으로 비교. 세후 근사 병기.
#   2) 기간: 동일 trailing 창(1·3·6M, 1·2·3Y), 기준월 = 직전 완결 월봉 (런북 규칙).
#      누적·연환산은 상품별 공시기간이 달라 비교 제외. 1주는 월간 엔진이라 제외.
#   3) 편향 공시: 테스트베드=실계좌(수수료 반영), 본 엔진=백테스트(5bps 세전/세후근사).
#      백테스트 대 실계좌 비교는 본 엔진에 유리한 구조적 편향이 있다.
#   4) MDD: 상품은 공시시작 이후, 본 엔진은 3Y 창 기준 — 정의 상이함을 명시.
#   5) 'BM' 시트는 지수가 아니라 유형 평균으로 판단(회전률·종목수 포함) → 참고선으로만.
#   6) 본 비교는 사전 등록 검증이 아닌 탐색·마케팅 참고 자료다. 성과 주장에는 봉인된
#      p1~p5 체계만 사용한다.

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from typing import Optional

from etf_hmm_engine_base import *  # noqa: F401,F403
from etf_hmm_engine_base import _profile_from_args
import etf_hmm_p5_krw_tax as p5

TYPE_MAP = {"공격형": "적극투자형", "중립형": "위험중립형", "보수형": "안전추구형"}
WINDOWS = [("1개월", 1), ("3개월", 3), ("6개월", 6), ("1년", 12), ("2년", 24), ("3년", 36)]


def _trailing(r: pd.Series, months: int) -> float:
    s = r.tail(months)
    if len(s) < months:
        return float("nan")
    return float((1 + s).prod() - 1) * 100.0


def _mdd_pct(r: pd.Series) -> float:
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min()) * 100.0


def _pctile(dist: pd.Series, value: float) -> float:
    d = dist.dropna()
    if not len(d) or np.isnan(value):
        return float("nan")
    return float((d < value).mean() * 100.0)


def run_compare(csv_path: str = "safe_type_testbed_clean.csv", age: str = "40대",
                use_synth: bool = False, start: str = "1990-01-01") -> int:
    print("=" * 92)
    print(f"P6 RA테스트베드 비교 (탐색·참고용) | config {CONFIG['_config_hash']} / tables {CONFIG['_tables_hash']}")
    print("주의: 사전 등록 검증이 아님. 실계좌(수수료 반영) 대 백테스트 비교로 본 엔진 우호 편향 존재.")
    print("=" * 92)

    tb = pd.read_csv(csv_path)
    prices, factors, cash, warns, _ = load_base_data(use_synth=use_synth, start=start, end=None)
    for w in warns:
        print(f"[경고] {w}")

    rows, notes = [], []
    fx_ret = None
    for risk, tb_type in TYPE_MAP.items():
        res = simulate(factors, prices, cash, _profile_from_args(risk, age), CONFIG, layer="L3")
        r_usd = res.perf["return"]
        # 기준월 = 직전 완결 월봉 (진행 중 당월 바 제외 — 런북 규칙)
        idx = r_usd.index
        today = pd.Timestamp.today()
        if idx[-1].to_period("M") == today.to_period("M"):
            r_usd = r_usd.iloc[:-1]
        if fx_ret is None:
            fx, fx_src = p5._fetch_usdkrw(start, None, use_synth, r_usd.index)
            fx_ret = fx.reindex(r_usd.index).ffill().pct_change().fillna(0.0)
            print(f"[FX] {fx_src} / 기준월(직전 완결): {r_usd.index[-1].date()}")
        r_krw = p5._to_krw(r_usd, fx_ret.reindex(r_usd.index).fillna(0.0))
        noncash = res.weights[[c for c in res.weights.columns if c != "Cash"]].sum(axis=1)
        # [수리] 완결월 트림 후 인덱스 정렬 — turnover/비중도 동일 구간으로 맞춘다
        to_al = res.perf["turnover"].reindex(r_usd.index)
        nc_al = noncash.reindex(r_usd.index)
        r_at = p5._to_krw(p5._annual_tax_series(r_usd, to_al, nc_al),
                          fx_ret.reindex(r_usd.index).fillna(0.0))

        grp = tb[tb["유형"] == tb_type]
        for wname, m in WINDOWS:
            ours_pre, ours_at = _trailing(r_krw, m), _trailing(r_at, m)
            col = f"수익률_{wname}" if f"수익률_{wname}" in tb.columns else None
            dist = grp[col] if col else pd.Series(dtype=float)
            rows.append({
                "유형(엔진/테스트베드)": f"{risk}/{tb_type}", "창": wname,
                "엔진 KRW(세전)%": round(ours_pre, 2), "엔진 KRW(세후근사)%": round(ours_at, 2),
                "상품 중앙값%": round(float(dist.median()), 2) if len(dist) else np.nan,
                "상품 Q1~Q3%": (f"{dist.quantile(.25):.1f}~{dist.quantile(.75):.1f}" if len(dist) else "-"),
                "세전 백분위": round(_pctile(dist, ours_pre), 0),
                "세후 백분위": round(_pctile(dist, ours_at), 0),
            })
        mdd3 = _mdd_pct(r_krw.tail(36))
        notes.append(f"{risk}/{tb_type}: 엔진 3Y KRW MDD {mdd3:.1f}% vs 상품 MDD 중앙값 "
                     f"{grp['최대손실률'].median():.1f}% (정의 상이 — 상품은 공시시작 이후) / "
                     f"상품 수 {len(grp)}개")

    out = pd.DataFrame(rows)
    print("\n[유형별 trailing 성과 비교 — KRW, 기준월 = 직전 완결월]")
    print(out.to_string(index=False))
    print("\n[MDD 참고 (정의 상이 주의)]")
    for n in notes:
        print("  " + n)
    print("\n[해석 지침] 백분위 = 해당 유형 상품 중 엔진보다 낮은 수익률의 비율(높을수록 상위).")
    print("실계좌 대비 백테스트 편향을 감안해 세후근사 백분위를 보수 기준으로 삼는다.")
    print("본 자료는 탐색·참고용 — 대외 성과 주장에는 봉인 검증 체계(p1~p5)만 사용한다.")

    log_evaluation("p6_testbed", start, str(r_usd.index[-1].date()),
                   "테스트베드 비교" + (" | synth" if use_synth else ""))
    return 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="P6 — RA테스트베드 대비 위치 비교 (탐색용)")
    ap.add_argument("mode", choices=["compare"])
    ap.add_argument("--csv", default="safe_type_testbed_clean.csv")
    ap.add_argument("--age", default="40대", choices=["20대", "30대", "40대", "50대", "60대"])
    ap.add_argument("--start", default="1990-01-01")
    ap.add_argument("--synth", action="store_true")
    args = ap.parse_args()
    return run_compare(csv_path=args.csv, age=args.age, use_synth=args.synth, start=args.start)


if __name__ == "__main__":
    sys.exit(main())
