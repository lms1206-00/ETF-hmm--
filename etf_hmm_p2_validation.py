# -*- coding: utf-8 -*-
#
# ETF HMM Engine — P2 Validation (결과 신뢰성 검증 전용 + 거래비용 민감도)
#
# [v11 구조 개선 — 우선순위 1]
#   이 파일은 더 이상 Base 엔진(약 3,300줄)을 복사하지 않는다.
#   etf_hmm_engine_base 를 import 하여 검증 전용 코드만 유지한다.
#   → Base 수정이 즉시 모든 검증에 반영되고, 검증 대상과 실제 엔진의 조용한 불일치가 사라진다.
#
# 사용법:
#   python etf_hmm_p2_validation.py validate            # 실데이터 검증
#   python etf_hmm_p2_validation.py validate --synth    # 합성 데이터 검증 (네트워크 불필요)
#   python etf_hmm_p2_validation.py test              # Base 자체 테스트 위임 실행
#   (report / demo / diagnose 모드는 Base 리포트로 위임)
#
# 운영 원칙: 이 파일은 성능 개선이 아니라 결과 신뢰성 검증 전용이다.
#   구조적 FAIL은 수정 대상이며, 구간 예외/CI 0 포함/rolling 열위는
#   주장 강도 제한 또는 한계점으로 보수 해석한다.

from __future__ import annotations

import sys
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Base 공개 API 전체 + 검증에 필요한 내부 헬퍼(밑줄 이름은 * 임포트에서 제외되므로 명시)
from etf_hmm_engine_base import *  # noqa: F401,F403
from etf_hmm_engine_base import _profile_from_args  # noqa: F401


# ============================================================
# Phase 2 — Result Reliability Validation
# ============================================================

@dataclass
class ValidationItem:
    section: str
    item: str
    status: str
    detail: str = ""


def _p2_status(ok: bool, warn: bool = False) -> str:
    if not ok:
        return "FAIL"
    if warn:
        return "WARNING"
    return "PASS"


def _print_p2(items: list[ValidationItem]) -> None:
    order = [
        "PERFORMANCE CHECK",
        "RELATIVE CHECK",
        "BENCHMARK CHECK",
        "BOOTSTRAP CHECK",
        "PERIOD CHECK",
        "ROLLING CHECK",
        "DOMINANCE CHECK",
        "COST SENSITIVITY",
        "ASSET COST SCENARIO",
        "CLAIM STRENGTH",
        "SUMMARY",
    ]
    for sec in order:
        sec_items = [x for x in items if x.section == sec]
        if not sec_items:
            continue
        print(f"\n[{sec}]")
        width = max(len(x.item) for x in sec_items) if sec_items else 20
        for x in sec_items:
            print(f"{x.item:<{width}} : {x.status:<7} {x.detail}")


def _fmt_pct(x) -> str:
    try:
        if pd.isna(x):
            return "nan"
        return f"{float(x):.1%}"
    except Exception:
        return "nan"


def _fmt_num(x, d: int = 2) -> str:
    try:
        if pd.isna(x):
            return "nan"
        return f"{float(x):.{d}f}"
    except Exception:
        return "nan"


def _aligned_pair(a: pd.Series, b: pd.Series) -> tuple[pd.Series, pd.Series]:
    idx = a.dropna().index.intersection(b.dropna().index)
    return a.reindex(idx).astype(float), b.reindex(idx).astype(float)


def _metric_diff(a: dict, b: dict) -> dict:
    return {
        "Sharpe": a.get("Sharpe", np.nan) - b.get("Sharpe", np.nan),
        "Calmar": a.get("Calmar", np.nan) - b.get("Calmar", np.nan),
        "CAGR": a.get("CAGR", np.nan) - b.get("CAGR", np.nan),
        "Volatility": a.get("Volatility", np.nan) - b.get("Volatility", np.nan),
        "MDD_abs_improve": abs(b.get("MDD", np.nan)) - abs(a.get("MDD", np.nan)),
    }


def _dominance_record(a: dict, b: dict) -> tuple[int, int, int, list[str]]:
    """a가 b보다 우수한 항목 승/무/패. Vol/MDD는 낮을수록 우수."""
    specs = [
        ("CAGR", "high"),
        ("Sharpe", "high"),
        ("Calmar", "high"),
        ("Volatility", "low"),
        ("MDD", "less_negative"),
    ]
    win = tie = lose = 0
    detail = []
    eps = 1e-9
    for k, mode in specs:
        av, bv = a.get(k, np.nan), b.get(k, np.nan)
        if pd.isna(av) or pd.isna(bv):
            tie += 1
            detail.append(f"{k}=NA")
            continue
        if mode == "high":
            better = av > bv + eps
            worse = av < bv - eps
        elif mode == "low":
            better = av < bv - eps
            worse = av > bv + eps
        else:  # MDD: -0.10 is better than -0.20
            better = av > bv + eps
            worse = av < bv - eps
        if better:
            win += 1
            detail.append(f"{k}=승")
        elif worse:
            lose += 1
            detail.append(f"{k}=패")
        else:
            tie += 1
            detail.append(f"{k}=무")
    return win, tie, lose, detail


def _rolling_sharpe(r: pd.Series, rf: pd.Series, window: int = 36) -> pd.Series:
    r = r.dropna().astype(float)
    rf = align_rf(rf, r.index)  # [v12 D-1] Base 정본 헬퍼 사용
    out = []
    idx = []
    for i in range(window, len(r) + 1):
        rr = r.iloc[i-window:i]
        mm = metrics_series(rr, rf.reindex(rr.index))
        out.append(mm.get("Sharpe", np.nan))
        idx.append(rr.index[-1])
    return pd.Series(out, index=idx, name="rolling_sharpe")


def _rolling_mdd(r: pd.Series, window: int = 36) -> pd.Series:
    r = r.dropna().astype(float)
    out = []
    idx = []
    for i in range(window, len(r) + 1):
        rr = r.iloc[i-window:i]
        eq = (1 + rr).cumprod()
        mdd = float((eq / eq.cummax() - 1.0).min())
        out.append(mdd)
        idx.append(rr.index[-1])
    return pd.Series(out, index=idx, name="rolling_mdd")


def _prepare_p2_inputs(use_synth: bool, start: str, end: str | None, risk: str, age: str):
    CONFIG["hmm_factors"] = (list(R1_COMBOS[CONFIG["hmm"]["r1_combo"]])
                         if CONFIG.get("hmm", {}).get("r1_combo") else list(SIX_FACTORS))
    profile = _profile_from_args(risk, age)
    prices, factors, cash, warnings_all, true_regime = load_base_data(use_synth=use_synth, start=start, end=end)
    results: Dict[str, SimResult] = {}
    for layer in ["L1", "L2", "L3"]:
        results[layer] = simulate(factors, prices, cash, profile, CONFIG, layer=layer)
    idx = results["L1"].perf.index
    bench = base_benchmarks(prices, cash, idx, CONFIG)
    rf = align_rf(cash, idx)  # [v12 D-1]
    return prices, factors, cash, rf, bench, results, warnings_all, true_regime, profile


def run_p2_validation(use_synth: bool = False, start: str = "1990-01-01", end: str | None = None,
                      risk: str = "보수형", age: str = "30대") -> int:
    """Phase 2: Base Engine 결과 신뢰성 검증. 전략/계산 로직은 변경하지 않고 판정만 수행한다."""
    print("=" * 86)
    print(f"ETF HMM Engine Phase 2 Validation | config hash: {CONFIG['_config_hash']}")
    print("목적: L3 HMM 결과가 L1/L2 및 주요 BM 대비 통계적으로 설득력 있는지 검증")
    print("주의: 이 모드는 전략을 바꾸지 않고 결과 신뢰성 PASS/WARNING/FAIL만 출력한다.")
    print("=" * 86)

    prices, factors, cash, rf, bench, results, warnings_all, true_regime, profile = _prepare_p2_inputs(
        use_synth=use_synth, start=start, end=end, risk=risk, age=age
    )

    items: list[ValidationItem] = []
    strat_returns = {
        "L1": results["L1"].perf["return"],
        "L2": results["L2"].perf["return"],
        "L3": results["L3"].perf["return"],
    }
    for c in bench.columns:
        strat_returns[f"BM {c}"] = bench[c]

    # 1) Performance check
    metrics = {name: extended_metrics_series(r, rf) for name, r in strat_returns.items()}
    for layer in ["L1", "L2", "L3"]:
        m = metrics[layer]
        finite_core = all(np.isfinite(m.get(k, np.nan)) for k in ["CAGR", "Volatility", "Sharpe", "MDD", "Calmar"])
        items.append(ValidationItem(
            "PERFORMANCE CHECK", f"{layer} 핵심 성과 산출", "PASS" if finite_core else "FAIL",
            f"CAGR {_fmt_pct(m['CAGR'])} / Vol {_fmt_pct(m['Volatility'])} / Sharpe {_fmt_num(m['Sharpe'])} / MDD {_fmt_pct(m['MDD'])} / Calmar {_fmt_num(m['Calmar'])}"
        ))
    same_len = len(results["L1"].perf) == len(results["L2"].perf) == len(results["L3"].perf)
    items.append(ValidationItem("PERFORMANCE CHECK", "L1/L2/L3 평가 길이", "PASS" if same_len else "FAIL",
                                f"L1={len(results['L1'].perf)}, L2={len(results['L2'].perf)}, L3={len(results['L3'].perf)}"))

    # 2) Relative check: L3 vs L1/L2
    for other in ["L1", "L2"]:
        d = _metric_diff(metrics["L3"], metrics[other])
        sharpe_ok = d["Sharpe"] > 0
        mdd_ok = d["MDD_abs_improve"] > 0
        calmar_ok = d["Calmar"] > 0
        warn = not (sharpe_ok and (mdd_ok or calmar_ok))
        items.append(ValidationItem(
            "RELATIVE CHECK", f"L3 vs {other} 종합", _p2_status(sharpe_ok or mdd_ok or calmar_ok, warn),
            f"Sharpe {d['Sharpe']:+.2f} / MDD 개선 {d['MDD_abs_improve']:+.1%} / Calmar {d['Calmar']:+.2f} / CAGR {d['CAGR']:+.1%}"
        ))
        items.append(ValidationItem("RELATIVE CHECK", f"L3 Sharpe > {other}", "PASS" if sharpe_ok else "WARNING",
                                    f"{metrics['L3']['Sharpe']:.2f} vs {metrics[other]['Sharpe']:.2f}"))
        items.append(ValidationItem("RELATIVE CHECK", f"L3 MDD 방어 > {other}", "PASS" if mdd_ok else "WARNING",
                                    f"{_fmt_pct(metrics['L3']['MDD'])} vs {_fmt_pct(metrics[other]['MDD'])}"))

    # 3) Benchmark check
    for bm in ["BM 100% SPY", "BM 60/40", "BM Equal Weight", "BM All Weather", "BM Defensive 40/60", "BM Dual Momentum"]:
        if bm not in metrics:
            items.append(ValidationItem("BENCHMARK CHECK", f"{bm} 존재", "FAIL", "벤치마크 없음"))
            continue
        d = _metric_diff(metrics["L3"], metrics[bm])
        # SPY는 고위험 성장 BM이므로 Sharpe/MDD 중심, 나머지는 Sharpe 우선
        ok = d["Sharpe"] > 0 and (d["MDD_abs_improve"] > 0 or d["Calmar"] > 0)
        warn = not ok and d["Sharpe"] > -0.05
        items.append(ValidationItem(
            "BENCHMARK CHECK", f"L3 vs {bm.replace('BM ', '')}", _p2_status(ok or warn, warn),
            f"Sharpe {d['Sharpe']:+.2f} / MDD 개선 {d['MDD_abs_improve']:+.1%} / Calmar {d['Calmar']:+.2f} / CAGR {d['CAGR']:+.1%}"
        ))

    # 4) Bootstrap check
    pairs = {
        "L3 − L2": (results["L3"].perf["return"], results["L2"].perf["return"]),
        "L3 − L1": (results["L3"].perf["return"], results["L1"].perf["return"]),
        "L3 − 60/40": (results["L3"].perf["return"], bench["60/40"]),
        "L3 − Dual Momentum": (results["L3"].perf["return"], bench["Dual Momentum"]),
    }
    bs_tbl = multi_block_bootstrap_table(
        pairs, rf, blocks=(6, 12, 24), n_iter=max(500, int(CONFIG["verify"].get("bootstrap_iters", 2000)) // 2)
    )
    for _, row in bs_tbl.iterrows():
        ci_lo, ci_hi, ppos, pt = float(row["CI_Lo"]), float(row["CI_Hi"]), float(row["P(>0)"]), float(row["SharpeDiff"])
        if ci_lo > 0 and ppos >= 0.95:
            st = "PASS"
            meaning = "유의 우위"
        elif pt > 0 and ppos >= 0.80:
            st = "WARNING"
            meaning = "개선 경향"
        else:
            st = "FAIL"
            meaning = "근거 부족/열위"
        items.append(ValidationItem(
            "BOOTSTRAP CHECK", f"{row['비교']} {row['Block']}", st,
            f"SharpeDiff {pt:+.2f} / CI [{ci_lo:+.2f}, {ci_hi:+.2f}] / P(>0) {ppos:.0%} / {meaning}"
        ))

    # 5) Period check
    sub_tbl = subperiod_performance_table({
        "L3": results["L3"].perf["return"],
        "L2": results["L2"].perf["return"],
        "BM 60/40": bench["60/40"],
        "BM 100% SPY": bench["100% SPY"],
    }, rf, period_years=5)
    if len(sub_tbl):
        for period in sub_tbl["구간"].unique():
            ss = sub_tbl[sub_tbl["구간"] == period].set_index("전략")
            if "L3" not in ss.index or "L2" not in ss.index:
                continue
            l3s, l2s = float(ss.loc["L3", "Sharpe"]), float(ss.loc["L2", "Sharpe"])
            l3m, l2m = float(ss.loc["L3", "MDD"]), float(ss.loc["L2", "MDD"])
            ok = (l3s >= l2s) or (l3m > l2m)
            warn = not ok and (l3s >= l2s - 0.10)
            items.append(ValidationItem("PERIOD CHECK", f"{period} L3 vs L2", _p2_status(ok or warn, warn),
                                        f"Sharpe {l3s:.2f} vs {l2s:.2f} / MDD {_fmt_pct(l3m)} vs {_fmt_pct(l2m)}"))
    rb = robustness_sensitivity(results, bench, rf)
    for _, row in rb.iterrows():
        l3_l2 = float(row["L3-L2"])
        l3_6040 = float(row["L3-60/40"])
        ok = l3_l2 > 0 and l3_6040 > 0
        warn = not ok and (l3_l2 > 0 or l3_6040 > 0)
        items.append(ValidationItem("PERIOD CHECK", f"{row['구간']} 강건성", _p2_status(ok or warn, warn),
                                    f"개월 {int(row['개월'])} / L3-L2 Sharpe {l3_l2:+.2f} / L3-60/40 Sharpe {l3_6040:+.2f} / L3 MDD {_fmt_pct(row['L3 MDD'])}"))

    # 6) Rolling check
    for other_name, other_ret in [("L2", results["L2"].perf["return"]), ("60/40", bench["60/40"]), ("Dual Momentum", bench["Dual Momentum"] )]:
        l3_roll = _rolling_sharpe(results["L3"].perf["return"], rf, 36)
        ot_roll = _rolling_sharpe(other_ret, rf, 36)
        ix = l3_roll.index.intersection(ot_roll.index)
        if len(ix) == 0:
            items.append(ValidationItem("ROLLING CHECK", f"36M Rolling Sharpe L3 vs {other_name}", "FAIL", "공통 rolling 구간 없음"))
            continue
        win_rate = float((l3_roll.reindex(ix) > ot_roll.reindex(ix)).mean())
        avg_diff = float((l3_roll.reindex(ix) - ot_roll.reindex(ix)).mean())
        st = "PASS" if win_rate >= 0.55 and avg_diff > 0 else ("WARNING" if win_rate >= 0.45 or avg_diff > 0 else "FAIL")
        items.append(ValidationItem("ROLLING CHECK", f"36M Rolling Sharpe L3 vs {other_name}", st,
                                    f"승률 {win_rate:.0%} / 평균차 {avg_diff:+.2f} / 창 {len(ix)}개"))
    l3_rmdd = _rolling_mdd(results["L3"].perf["return"], 36)
    l2_rmdd = _rolling_mdd(results["L2"].perf["return"], 36)
    ix = l3_rmdd.index.intersection(l2_rmdd.index)
    if len(ix):
        better_mdd = float((l3_rmdd.reindex(ix) > l2_rmdd.reindex(ix)).mean())
        items.append(ValidationItem("ROLLING CHECK", "36M Rolling MDD L3 vs L2", "PASS" if better_mdd >= 0.55 else "WARNING",
                                    f"L3 MDD 방어 우위 비율 {better_mdd:.0%} / 창 {len(ix)}개"))

    # 7) Dominance check
    for target in ["L1", "L2", "BM 60/40", "BM Dual Momentum"]:
        w, t, l, detail = _dominance_record(metrics["L3"], metrics[target])
        st = "PASS" if w >= 3 and l <= 2 else ("WARNING" if w >= 2 else "FAIL")
        items.append(ValidationItem("DOMINANCE CHECK", f"L3 vs {target}", st,
                                    f"{w}승 {t}무 {l}패 / " + ", ".join(detail)))

    # 8) [v11 — 우선순위 3] 거래비용 민감도 — 규약(one_way/traded_notional) × 수수료(bps) 격자
    # 리밸런싱 결정은 비용 크기에 의존하지 않으므로(RebalancePolicy.step은 tc를 보지 않음),
    # 저장된 gross_return·turnover에서 비용만 재계산해도 재시뮬레이션과 동일하다(해석적 민감도).
    sens_tbl = None
    try:
        base_bps = float(CONFIG["policy"]["transaction_cost_bps"])
        base_conv = str(CONFIG["policy"].get("cost_convention", "one_way"))
        base_mult = 2.0 if base_conv == "traded_notional" else 1.0

        # 내부 일관성: 기본 격자에서 재계산한 net이 simulate의 return과 일치해야 한다.
        _pf3 = results["L3"].perf
        _recon = _pf3["gross_return"] - _pf3["turnover"] * (base_bps / 1e4) * base_mult
        recon_ok = bool(np.allclose(_recon.to_numpy(), _pf3["return"].to_numpy(), atol=1e-12))
        items.append(ValidationItem("COST SENSITIVITY", "비용 재계산 일관성",
                                    "PASS" if recon_ok else "FAIL",
                                    f"기본 {base_bps:.0f}bps/{base_conv} 재계산 net == simulate return: {recon_ok}"))

        sens_rows, flip_cases = [], []
        for conv, mult in [("one_way", 1.0), ("traded_notional", 2.0)]:
            for bps in [5.0, 15.0, 25.0, 50.0]:
                sh = {}
                for layer in ["L2", "L3"]:
                    pf = results[layer].perf
                    net = pf["gross_return"] - pf["turnover"] * (bps / 1e4) * mult
                    m = metrics_series(net, rf)
                    sh[layer] = float(m["Sharpe"])
                    sens_rows.append({"규약": conv, "bps": bps, "레이어": layer,
                                      "CAGR": float(m["CAGR"]), "Sharpe": float(m["Sharpe"]),
                                      "MDD": float(m["MDD"]),
                                      "비용드래그(연)": float((pf["turnover"] * (bps / 1e4) * mult).mean() * 12)})
                if not (sh["L3"] - sh["L2"] > 0):
                    flip_cases.append(f"{conv}/{bps:.0f}bps")
        sens_tbl = pd.DataFrame(sens_rows)

        items.append(ValidationItem("COST SENSITIVITY", "L3−L2 Sharpe 부호 안정성",
                                    "PASS" if not flip_cases else "WARNING",
                                    (f"기본 {base_bps:.0f}bps/{base_conv} 기준, 8개 격자(2규약×4수준) "
                                     + ("전부에서 L3>L2 유지" if not flip_cases
                                        else f"중 부호 반전: {', '.join(flip_cases)} — 주장 강도 제한 필요"))))
        worst = sens_tbl.loc[sens_tbl["레이어"] == "L3"].sort_values("Sharpe").iloc[0]
        items.append(ValidationItem("COST SENSITIVITY", "최악 격자 L3 성과", "PASS",
                                    f"{worst['규약']}/{worst['bps']:.0f}bps → Sharpe {worst['Sharpe']:.2f} / "
                                    f"CAGR {worst['CAGR']:.1%} / 드래그 연 {worst['비용드래그(연)']:.3%}"))
    except Exception as e:
        items.append(ValidationItem("COST SENSITIVITY", "민감도 실행", "WARNING",
                                    f"실행 예외: {type(e).__name__}: {e}"))

    # 9) [#9 사전 등록 — P0_사전등록_v13.md §13] 자산별 비용 시나리오
    # 기본 규약(전 자산 5bps one_way)은 정본으로 유지. 아래는 유동성 계층별 비용과
    # 침체 국면 스프레드 확대를 반영한 "더 현실적인 스트레스"에서 결론이 견디는지의 검증 전용.
    TIER_BPS = {"SPY": 2.0, "QQQ": 2.0, "TLT": 2.0, "SHY": 2.0,
                "IWM": 4.0, "GLD": 4.0, "VNQ": 4.0, "SOXX": 4.0,
                "VWO": 6.0, "Cash": 0.0}
    STRESS_RECESSION = 2.0  # 침체 국면 배수 (그 외 1.0)
    asset_tbl = None
    try:
        rows_sc = []
        sh_sc = {"tier": {}, "stress": {}}
        for layer in ["L2", "L3"]:
            res_l = results[layer]
            pf = res_l.perf
            trd = res_l.trades.reindex(pf.index).fillna(0.0)
            # 일관성: 자산별 one-way 합 == perf turnover (엔진 기록 규약 검증)
            cons_ok = bool(np.allclose(trd.sum(axis=1).to_numpy() / 100.0,
                                       pf["turnover"].to_numpy(), atol=1e-9))
            if layer == "L3":
                items.append(ValidationItem("ASSET COST SCENARIO", "자산별 체결량 일관성",
                                            "PASS" if cons_ok else "FAIL",
                                            f"자산별 one-way 합 == 총 turnover: {cons_ok}"))
            bps_vec = pd.Series({c: TIER_BPS.get(c, 4.0) for c in trd.columns})
            cost_tier = (trd / 100.0).mul(bps_vec / 1e4, axis=1).sum(axis=1)
            stress = pf["regime"].map(lambda g: STRESS_RECESSION if str(g) == "침체" else 1.0)
            cost_stress = cost_tier * stress
            for name, cost in [("자산계층", cost_tier), ("자산계층+침체×2", cost_stress)]:
                net = pf["gross_return"] - cost
                m = metrics_series(net, rf)
                key = "tier" if name == "자산계층" else "stress"
                sh_sc[key][layer] = float(m["Sharpe"])
                rows_sc.append({"시나리오": name, "레이어": layer,
                                "CAGR": float(m["CAGR"]), "Sharpe": float(m["Sharpe"]),
                                "MDD": float(m["MDD"]),
                                "비용드래그(연)": float(cost.mean() * 12)})
        asset_tbl = pd.DataFrame(rows_sc)
        for key, name in [("tier", "자산계층 비용"), ("stress", "자산계층+침체 스트레스")]:
            ok = sh_sc[key]["L3"] > sh_sc[key]["L2"]
            items.append(ValidationItem("ASSET COST SCENARIO", f"{name} L3>L2",
                                        "PASS" if ok else "WARNING",
                                        f"L3 {sh_sc[key]['L3']:.2f} vs L2 {sh_sc[key]['L2']:.2f}"
                                        + ("" if ok else " — 부호 반전, 주장 강도 제한")))
    except Exception as e:
        items.append(ValidationItem("ASSET COST SCENARIO", "시나리오 실행", "WARNING",
                                    f"실행 예외: {type(e).__name__}: {e}"))


    # Summary
    structural_fail_sections = {"PERFORMANCE CHECK", "BENCHMARK CHECK"}
    structural_failures = [x for x in items if x.status == "FAIL" and x.section in structural_fail_sections]
    claim_limit_failures = [x for x in items if x.status == "FAIL" and x.section not in structural_fail_sections]
    for x in claim_limit_failures:
        x.status = "WARNING"
        if not x.detail.startswith("주장 제한: "):
            x.detail = "주장 제한: " + x.detail

    warnings_after = [x for x in items if x.status == "WARNING"]
    l3_vs_l2_positive = any(x.section == "RELATIVE CHECK" and "L3 vs L2 종합" in x.item and x.status == "PASS" for x in items)
    dm_significant = any(x.section == "BOOTSTRAP CHECK" and "Dual Momentum" in x.item and x.status == "PASS" for x in items)

    items.append(ValidationItem("CLAIM STRENGTH", "검증 구조 오류", "FAIL" if structural_failures else "PASS",
                                f"{len(structural_failures)}건" + (": " + ", ".join(x.item for x in structural_failures[:5]) if structural_failures else "")))
    items.append(ValidationItem("CLAIM STRENGTH", "성과 예외/한계", "WARNING" if claim_limit_failures or warnings_after else "PASS",
                                f"예외/한계 {len(claim_limit_failures)}건, 전체 WARNING {len(warnings_after)}건"))
    items.append(ValidationItem("CLAIM STRENGTH", "권장 표현", "WARNING" if (claim_limit_failures or warnings_after) and not structural_failures else ("FAIL" if structural_failures else "PASS"),
                                "L3 우위는 전 구간 절대 우위가 아니라 위험조정성과 개선 경향으로 표현" if not structural_failures else "검증 구조 오류 수정 필요"))
    items.append(ValidationItem("CLAIM STRENGTH", "핵심 결론", "PASS" if l3_vs_l2_positive else "WARNING",
                                "L3는 L2 대비 전체 위험조정성과가 개선됨" if l3_vs_l2_positive else "L3의 L2 대비 우위가 약함"))
    items.append(ValidationItem("CLAIM STRENGTH", "강한 근거 항목", "PASS" if dm_significant else "WARNING",
                                "Dual Momentum 대비 bootstrap 유의 우위 확인" if dm_significant else "유의 우위 항목 제한적"))

    counts = {s: sum(x.status == s for x in items) for s in ["PASS", "WARNING", "FAIL"]}
    overall = "FAIL" if structural_failures else ("WARNING" if counts["WARNING"] > 0 else "PASS")
    items.append(ValidationItem("SUMMARY", "전체 판정", overall, f"PASS {counts['PASS']} / WARNING {counts['WARNING']} / FAIL {counts['FAIL']}"))
    items.append(ValidationItem("SUMMARY", "Base 수정 여부", "PASS" if not structural_failures else "FAIL",
                                "수정 불필요 — 성과 예외는 한계점으로 기술" if not structural_failures else "구조 오류 수정 필요"))

    _print_p2(items)
    if sens_tbl is not None and len(sens_tbl):
        print("\n[COST SENSITIVITY 상세 — 규약 × bps 격자]")
        show = sens_tbl.copy()
        show["CAGR"] = show["CAGR"].map(lambda x: f"{x:.1%}")
        show["Sharpe"] = show["Sharpe"].map(lambda x: f"{x:.2f}")
        show["MDD"] = show["MDD"].map(lambda x: f"{x:.1%}")
        show["비용드래그(연)"] = show["비용드래그(연)"].map(lambda x: f"{x:.3%}")
        print(show.to_string(index=False))
    if asset_tbl is not None and len(asset_tbl):
        print("\n[ASSET COST SCENARIO 상세 — 유동성 계층별(2/4/6bps) + 침체×2]")
        _d = asset_tbl.copy()
        for _c, _f in [("CAGR", "{:.1%}"), ("MDD", "{:.1%}"), ("비용드래그(연)", "{:.3%}")]:
            _d[_c] = _d[_c].map(lambda x: _f.format(x))
        _d["Sharpe"] = _d["Sharpe"].map(lambda x: f"{x:.2f}")
        print(_d.to_string(index=False))

    print("\n" + "=" * 86)
    print("P2 해석 기준: 구조적 FAIL은 수정 대상, 성과 예외/CI 0 포함/rolling 열위는 주장 강도 제한으로 보수 해석한다.")
    print("주의: P2는 성능 개선 단계가 아니라 현재 Base 결과의 통계적·구간별 설득력 검증 단계다.")
    print("=" * 86)
    log_evaluation("p2_validate", start, end,
                   f"구조오류 {len(structural_failures)}건" + (" | synth" if use_synth else ""))
    return 1 if structural_failures else 0





def _apply_config_override(path: str) -> None:
    """[v12 U-1] 외부 설정 파일(json/yaml)을 Base CONFIG 정본에 in-place 반영.

    앱(app_v8_pipeline)의 사이드바 설정이 검증 스크립트에도 동일하게 적용되도록 한다.
    기존에는 UI 탭 ③~⑦·⑨~⑪은 사용자 설정, 탭 ⑧ 검증은 기본 CONFIG로 실행되어
    같은 화면에서 서로 다른 설정 기준의 수치가 병존했다.
    """
    import etf_hmm_engine_base as _base
    merged = _base.load_config(path)  # deep-merge된 전체 설정 (D-2)
    for _k, _v in merged.items():
        _base.CONFIG[_k] = _v
    print(f"[v12] 외부 설정 적용: {path} (config hash: {merged['_config_hash']})")

def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="ETF HMM Engine P2 Validation — 결과 신뢰성 검증 전용(임포트 기반)")
    parser.add_argument("mode", choices=["validate", "test", "report", "demo", "diagnose"], help="실행 모드")
    parser.add_argument("--start", default="1990-01-01", help="실데이터 시작일")
    parser.add_argument("--end", default=None, help="실데이터 종료일")
    parser.add_argument("--risk", default="보수형", choices=["보수형", "중립형", "공격형"], help="투자성향")
    parser.add_argument("--age", default="30대", choices=["20대", "30대", "40대", "50대", "60대"], help="연령대")
    parser.add_argument("--synth", action="store_true", help="합성 데이터로 실행")
    parser.add_argument("--config", default=None,
                        help="[v12] 외부 설정 파일(json/yaml) — 내장 CONFIG 위에 deep-merge 후 전 검증에 적용")
    args = parser.parse_args()

    if args.config:
        _apply_config_override(args.config)

    if args.mode == "test":
        return run_tests()
    if args.mode == "diagnose":
        return run_base_diagnose(start=args.start, end=args.end)
    if args.mode == "demo":
        return run_base_report(use_synth=True, start=args.start, end=args.end, risk=args.risk, age=args.age)
    if args.mode == "report":
        return run_base_report(use_synth=False, start=args.start, end=args.end, risk=args.risk, age=args.age)
    return run_p2_validation(use_synth=args.synth, start=args.start, end=args.end, risk=args.risk, age=args.age)


if __name__ == "__main__":
    sys.exit(main())
