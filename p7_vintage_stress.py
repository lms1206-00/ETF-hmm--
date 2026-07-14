# -*- coding: utf-8 -*-
#
# ETF HMM Engine — P7 빈티지 스트레스 (V1-b): CLI 교란 몬테카를로
# 사전 등록: P0_사전등록_v13.md §20 — 판정 기준은 결과 확인 전 고정, 파라미터 조정 금지.
#
# 설계: OECD_CLI 전 구간에 N(0, σ) 독립 교란 → cli_dir_3m 재계산 → L3 전체 재시뮬레이션 × trials.
#       (전 구간 교란은 끝점 전용 교란보다 노이즈 과다 방향의 보수적 근사 — §20.2)
# 측정: ① 확정 국면 월별 일치율(대조=무교란 기준) ② 현재월(직전 완결월) 국면 뒤집힘 비율
#       ③ 침체 run 개수 분포(whipsaw 감시)
#
# 사용법: python p7_vintage_stress.py stress --trials 30 --sigma 0.10 [--synth]

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from typing import Optional

from etf_hmm_engine_base import *  # noqa: F401,F403
from etf_hmm_engine_base import _profile_from_args


def _confirmed_regime(factors, prices, cash) -> pd.Series:
    res = simulate(factors, prices, cash, _profile_from_args("중립형", "40대"), CONFIG, layer="L3")
    rl = res.regime_log
    s = rl["regime"].astype(str)
    # 직전 완결월 기준으로 절단 (진행 중 당월 바 제외 — 런북 규칙)
    if s.index[-1].to_period("M") == pd.Timestamp.today().to_period("M"):
        s = s.iloc[:-1]
    return s


def _recession_runs(s: pd.Series) -> int:
    prev, runs = None, 0
    for v in s:
        if v == "침체" and prev != "침체":
            runs += 1
        prev = v
    return runs


def run_stress(trials: int = 30, sigma: float = 0.10, use_synth: bool = False,
               start: str = "1990-01-01", seed: int = 20260709) -> int:
    print("=" * 90)
    print(f"P7 빈티지 스트레스 (V1-b) | config {CONFIG['_config_hash']} / tables {CONFIG['_tables_hash']}")
    print(f"설계: CLI 전 구간 N(0, {sigma}) 교란 × {trials}회 → 국면 경로 안정성 (§20.2, 보수적 근사)")
    print("주의: 판정 기준은 §20.3에 사전 고정. 이 검증으로 파라미터를 조정하지 않는다.")
    print("=" * 90)

    prices, factors, cash, warns, _ = load_base_data(use_synth=use_synth, start=start, end=None)
    for w in warns:
        print(f"[경고] {w}")

    base_regime = _confirmed_regime(factors, prices, cash)
    cur_month, cur_regime = base_regime.index[-1], str(base_regime.iloc[-1])
    base_runs = _recession_runs(base_regime)
    print(f"[기준] 현재월 {cur_month.date()} = {cur_regime} / 침체 run {base_runs}개 / {len(base_regime)}개월")

    rng = np.random.default_rng(seed)
    agree, flips, runs_dist = [], 0, []
    for t in range(trials):
        f2 = factors.copy()
        noise = rng.normal(0.0, sigma, len(f2))
        f2["OECD_CLI"] = f2["OECD_CLI"] + noise
        if "cli_dir_3m" in f2.columns:
            f2["cli_dir_3m"] = f2["OECD_CLI"].diff(3)
            f2 = f2.dropna()
        r = _confirmed_regime(f2, prices, cash)
        common = base_regime.index.intersection(r.index)
        a = float((r.reindex(common) == base_regime.reindex(common)).mean())
        agree.append(a)
        if str(r.iloc[-1]) != cur_regime:
            flips += 1
        runs_dist.append(_recession_runs(r))
        print(f"  [{t+1:2d}/{trials}] 일치율 {a:.1%} / 현재월 {str(r.iloc[-1])}"
              + (" (뒤집힘!)" if str(r.iloc[-1]) != cur_regime else "")
              + f" / 침체 run {runs_dist[-1]}")

    agree = pd.Series(agree)
    flip_rate = flips / trials
    print("\n" + "-" * 90)
    print(f"[V1-b 결과] σ={sigma} / {trials}회")
    print(f"  확정 국면 월별 일치율: 중앙값 {agree.median():.1%} / 최소 {agree.min():.1%} / Q1 {agree.quantile(.25):.1%}")
    print(f"  현재월({cur_month.date()}) 국면 뒤집힘: {flips}/{trials} = {flip_rate:.0%}")
    print(f"  침체 run 수: 기준 {base_runs} / 교란 중앙값 {np.median(runs_dist):.0f} / 최대 {max(runs_dist)}")
    p1 = "PASS" if flip_rate < 0.20 else "미달"
    p2 = "PASS" if agree.median() >= 0.90 else "미달"
    print(f"\n[§20.3 판정] ① 현재월 뒤집힘 <20%: {p1} ({flip_rate:.0%})  ② 일치율 중앙값 ≥90%: {p2} ({agree.median():.1%})")
    print("해석: 미달 시 파라미터 조정이 아니라 공시·운영 절차 강화로 대응한다 (§20.3).")

    log_evaluation("p7_vintage_stress", start, str(cur_month.date()),
                   f"sigma={sigma} trials={trials} flip={flip_rate:.0%} agree_med={agree.median():.1%}"
                   + (" | synth" if use_synth else ""))
    return 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="P7 — CLI 빈티지 교란 몬테카를로 (V1-b)")
    ap.add_argument("mode", choices=["stress"])
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--sigma", type=float, default=0.10, choices=[0.10, 0.20],
                    help="§20.2 사전 등록 브래킷 외 값 금지")
    ap.add_argument("--start", default="1990-01-01")
    ap.add_argument("--synth", action="store_true")
    args = ap.parse_args()
    return run_stress(trials=args.trials, sigma=args.sigma, use_synth=args.synth, start=args.start)


if __name__ == "__main__":
    sys.exit(main())
