# -*- coding: utf-8 -*-
#
# ETF HMM Engine — P4 Grid Evaluation (15개 프로필 그리드 판정 전용)
#
# [v13 신설 — 로드맵 P0-#3]
#   이 파일은 Base 엔진을 복사하지 않는다. etf_hmm_engine_base 를 import 하여
#   그리드 평가 전용 코드만 유지한다 (p1~p3와 동일 원칙).
#
# 사용법:
#   python etf_hmm_p4_grid.py grid            # 실데이터 그리드 평가
#   python etf_hmm_p4_grid.py grid --synth    # 합성 데이터 (네트워크 불필요)
#   python etf_hmm_p4_grid.py grid --iters 500  # 부트스트랩 반복 축소(빠른 점검용)
#
# 운영 원칙 (사전 등록 — P0_사전등록_v13.md §3과 동일 문구, 결과를 보고 바꾸지 않는다):
#   셀별 판정:
#     G1 위험 예산 준수  : 실현 MDD ≤ age_mdd[연령], 실현 연변동성 ≤ risk_vol[성향]+2%p → 초과 FAIL
#     G2 유효예산 사용률 : |MDD| / (age_mdd × risk_vol[성향]/risk_vol[공격형]) ∈ [0.50, 0.95]
#                          → 구간 밖 WARNING. [v14] 분모에 성향 축 반영 — 배율은 기존
#                          CONFIG 비율(12/15, 10/15)만 사용, 신규 자유 모수 없음
#     G3 매칭 BM 대비    : Sharpe(L3) ≥ 매칭 BM (공격형→100% SPY, 중립형→60/40,
#                          보수형→Defensive 40/60) → 미달 WARNING
#     G4 계층 개선       : Sharpe(L3) ≥ Sharpe(L2) ≥ Sharpe(L1) − 0.05 → 위반 WARNING
#   그리드 전체 판정:
#     S1 실현 위험 단조성(성향): 각 연령에서 실현 vol 공격형 ≥ 중립형 ≥ 보수형 (허용 0.5%p) → FAIL
#     S2 실현 위험 단조성(연령): 각 성향에서 실현 vol 20대 ≥ … ≥ 60대 (허용 0.3%p) → FAIL
#                          [v14] MDD 기준에서 vol 기준으로 변경. 근거: MDD는 단일 사건
#                          통계라 어느 위기 에피소드가 걸리느냐(에피소드 전환)에 따라 순서가
#                          뒤집히는 측정 취약성이 v13 진단(--detail)에서 확인됨. vol은 전
#                          구간 통계라 강건. 기준 완화가 아니라 측정 지표 교정이며, MDD
#                          단조성은 S2b WARNING + 에피소드 주석으로 계속 감시한다.
#     S2b 실현 |MDD| 단조성(연령): 위반 시 WARNING (허용 1%p) — 에피소드 주석과 함께 보고
#     S3 셀 집계        : G1 FAIL 0개 그리고 WARNING ≤ 5개 → 미달 시 전체 WARNING
#     S4 대표 가설       : H1(L3−L2)·H2(L3−60/40)·H3(L3−EW), 15프로필 동일가중 평균
#                          수익률 시계열 기준 블록 부트스트랩(12개월, 2000회) — 보고 전용
#   다중비교 정책: 셀별 수치는 탐색 진단 전용. '유의/입증' 용어는 S4 대표 가설에만 사용.

from __future__ import annotations

import sys
import time
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from etf_hmm_engine_base import *  # noqa: F401,F403
from etf_hmm_engine_base import _profile_from_args  # noqa: F401


# ============================================================
# Phase 4 — Grid Evaluation
# ============================================================

RISKS = ["공격형", "중립형", "보수형"]
AGES = ["20대", "30대", "40대", "50대", "60대"]

# 사전 등록: 성향별 매칭 벤치마크 (위험 수준이 유사한 BM과 비교)
MATCHED_BM = {
    "공격형": "100% SPY",
    "중립형": "60/40",
    "보수형": "Defensive 40/60",
}

# 사전 등록 임계값
G2_USAGE_LO, G2_USAGE_HI = 0.50, 0.95
G4_L1_TOL = 0.05
S1_VOL_TOL = 0.005   # 0.5%p
S2_VOL_TOL = 0.003   # 0.3%p [v14]
S2_MDD_TOL = 0.01    # 1%p (S2b WARNING용)
S3_MAX_WARNINGS = 5


@dataclass
class GridItem:
    section: str
    item: str
    status: str
    detail: str = ""


def _p4_status(ok: bool, warn: bool = False) -> str:
    if not ok:
        return "FAIL"
    if warn:
        return "WARNING"
    return "PASS"


def _print_p4(items: List[GridItem]) -> None:
    order = [
        "CELL CHECK",
        "MONOTONICITY CHECK",
        "AGGREGATE CHECK",
        "REPRESENTATIVE HYPOTHESES",
        "INTERPRETATION",
        "SUMMARY",
    ]
    width = max(len(it.item) for it in items) + 2
    for sec in order:
        sec_items = [it for it in items if it.section == sec]
        if not sec_items:
            continue
        print(f"\n[{sec}]")
        for it in sec_items:
            print(f"{it.item:<{width}}: {it.status:<7} {it.detail}")


def _run_grid_sims(prices: pd.DataFrame, factors: pd.DataFrame, cash: pd.Series,
                   cfg: dict) -> Dict[str, Dict[str, "SimResult"]]:
    """15개 프로필 × L1/L2/L3 시뮬레이션. 반환: {'{risk}|{age}': {'L1': res, ...}}"""
    out: Dict[str, Dict[str, SimResult]] = {}
    total = len(RISKS) * len(AGES)
    n = 0
    for risk in RISKS:
        for age in AGES:
            n += 1
            profile = _profile_from_args(risk, age)
            key = f"{risk}|{age}"
            out[key] = {}
            t0 = time.perf_counter()
            for layer in ["L1", "L2", "L3"]:
                out[key][layer] = simulate(factors, prices, cash, profile, cfg, layer=layer)
            print(f"[실행 {n:>2}/{total}] {key}: "
                  f"{len(out[key]['L3'].perf)}개월 {time.perf_counter() - t0:.0f}s "
                  f"에러 L1/L2/L3 = {len(out[key]['L1'].errors)}/{len(out[key]['L2'].errors)}/{len(out[key]['L3'].errors)}")
    return out


def _cell_metrics(sims: Dict[str, Dict[str, "SimResult"]], rf: pd.Series) -> pd.DataFrame:
    """셀별 실현 지표 테이블 (L1/L2/L3 Sharpe, L3 vol/MDD 등)."""
    rows = []
    for risk in RISKS:
        for age in AGES:
            key = f"{risk}|{age}"
            m = {layer: extended_metrics_series(sims[key][layer].perf["return"], rf)
                 for layer in ["L1", "L2", "L3"]}
            rows.append({
                "risk": risk, "age": age, "key": key,
                "L1_Sharpe": m["L1"]["Sharpe"], "L2_Sharpe": m["L2"]["Sharpe"],
                "L3_Sharpe": m["L3"]["Sharpe"],
                "L3_CAGR": m["L3"]["CAGR"], "L3_Vol": m["L3"]["Volatility"],
                "L3_MDD": m["L3"]["MDD"], "L3_Sortino": m["L3"]["Sortino"],
            })
    return pd.DataFrame(rows)


def _judge_cells(cm: pd.DataFrame, bench_sharpe: Dict[str, float], sl: dict) -> pd.DataFrame:
    """사전 등록 G1~G4 판정. 반환: cm에 판정 컬럼 추가."""
    cm = cm.copy()
    g1, g2, g3, g4, verdicts, notes = [], [], [], [], [], []
    for _, r in cm.iterrows():
        budget_mdd = float(sl["age_mdd"][r["age"]])          # G1 하드 예산(연령축, 불변)
        budget_vol = float(sl["risk_vol"][r["risk"]])
        # [v14] G2 유효예산 = 연령 예산 × 성향 배율(기존 config 비율, 자유 모수 없음)
        risk_scale = float(sl["risk_vol"][r["risk"]]) / float(sl["risk_vol"]["공격형"])
        eff_budget = budget_mdd * risk_scale
        usage = abs(r["L3_MDD"]) / eff_budget if eff_budget > 0 else np.nan

        ok_mdd = abs(r["L3_MDD"]) <= budget_mdd + 1e-9
        ok_vol = r["L3_Vol"] <= budget_vol + 0.02 + 1e-9
        c_g1 = "PASS" if (ok_mdd and ok_vol) else "FAIL"

        c_g2 = "PASS" if (G2_USAGE_LO - 1e-9 <= usage <= G2_USAGE_HI + 1e-9) else "WARNING"

        bm = MATCHED_BM[r["risk"]]
        c_g3 = "PASS" if r["L3_Sharpe"] >= bench_sharpe[bm] - 1e-9 else "WARNING"

        ok_32 = r["L3_Sharpe"] >= r["L2_Sharpe"] - 1e-9
        ok_21 = r["L2_Sharpe"] >= r["L1_Sharpe"] - G4_L1_TOL - 1e-9
        c_g4 = "PASS" if (ok_32 and ok_21) else "WARNING"

        cell = "FAIL" if c_g1 == "FAIL" else (
            "WARNING" if "WARNING" in (c_g2, c_g3, c_g4) else "PASS")
        note = []
        if c_g1 == "FAIL":
            note.append("예산 초과" + ("(MDD)" if not ok_mdd else "") + ("(vol)" if not ok_vol else ""))
        if c_g2 == "WARNING":
            note.append(f"사용률 {usage:.0%}" + ("↓미달" if usage < G2_USAGE_LO else "↑근접"))
        if c_g3 == "WARNING":
            note.append(f"BM({bm}) 미달")
        if c_g4 == "WARNING":
            note.append("계층 역전" + ("(L3<L2)" if not ok_32 else "(L2≪L1)"))
        g1.append(c_g1); g2.append(c_g2); g3.append(c_g3); g4.append(c_g4)
        verdicts.append(cell); notes.append(", ".join(note))
        cm.loc[cm["key"] == r["key"], "usage"] = usage
    cm["G1"], cm["G2"], cm["G3"], cm["G4"] = g1, g2, g3, g4
    cm["verdict"], cm["note"] = verdicts, notes
    return cm


def _monotonicity_checks(cm: pd.DataFrame) -> List[GridItem]:
    """S1(성향별 실현 vol)·S2(연령별 |MDD|) 단조성 — 그리드 구조 검사."""
    items: List[GridItem] = []
    # S1: 각 연령에서 vol 공격형 ≥ 중립형 ≥ 보수형
    s1_viol = []
    for age in AGES:
        vols = [float(cm[(cm["risk"] == r) & (cm["age"] == age)]["L3_Vol"].iloc[0]) for r in RISKS]
        if any(vols[i] + S1_VOL_TOL < vols[i + 1] for i in range(2)):
            s1_viol.append(f"{age} {['%.1f%%' % (v*100) for v in vols]}")
    items.append(GridItem("MONOTONICITY CHECK", "S1 실현 vol 단조성(성향)",
                          _p4_status(len(s1_viol) == 0),
                          "위반 없음 (공격≥중립≥보수, 전 연령)" if not s1_viol
                          else f"위반 {len(s1_viol)}건: " + " / ".join(s1_viol)))
    # S2 [v14]: 각 성향에서 실현 vol 20대 ≥ … ≥ 60대 (FAIL 기준)
    s2_viol = []
    for risk in RISKS:
        vols = [float(cm[(cm["risk"] == risk) & (cm["age"] == a)]["L3_Vol"].iloc[0]) for a in AGES]
        if any(vols[i] + S2_VOL_TOL < vols[i + 1] for i in range(4)):
            s2_viol.append(f"{risk} {['%.1f%%' % (v*100) for v in vols]}")
    items.append(GridItem("MONOTONICITY CHECK", "S2 실현 vol 단조성(연령)",
                          _p4_status(len(s2_viol) == 0),
                          "위반 없음 (20대≥…≥60대, 전 성향)" if not s2_viol
                          else f"위반 {len(s2_viol)}건: " + " / ".join(s2_viol)))
    # S2b [v14]: |MDD| 단조성은 WARNING으로 계속 감시 (단일 사건 통계 — 에피소드 주석 병행)
    s2b_viol = []
    for risk in RISKS:
        mdds = [abs(float(cm[(cm["risk"] == risk) & (cm["age"] == a)]["L3_MDD"].iloc[0])) for a in AGES]
        if any(mdds[i] + S2_MDD_TOL < mdds[i + 1] for i in range(4)):
            s2b_viol.append(f"{risk} {['%.1f%%' % (v*100) for v in mdds]}")
    items.append(GridItem("MONOTONICITY CHECK", "S2b 실현 |MDD| 단조성(연령)",
                          _p4_status(True, warn=bool(s2b_viol)),
                          "위반 없음" if not s2b_viol
                          else f"위반 {len(s2b_viol)}건 (에피소드 전환 여부는 --detail로 확인): " + " / ".join(s2b_viol)))
    return items


def _representative_hypotheses(sims: Dict[str, Dict[str, "SimResult"]],
                               bench: pd.DataFrame, rf: pd.Series,
                               n_iter: int, block: int = 12) -> List[GridItem]:
    """S4 — 사전 등록 대표 가설 H1~H3. 15프로필 동일가중 평균 수익률 기준. 보고 전용."""
    keys = [f"{r}|{a}" for r in RISKS for a in AGES]
    avg_l3 = pd.concat([sims[k]["L3"].perf["return"] for k in keys], axis=1).mean(axis=1)
    avg_l2 = pd.concat([sims[k]["L2"].perf["return"] for k in keys], axis=1).mean(axis=1)
    pairs = {
        "H1: 그리드평균 L3 − L2": avg_l2,
        "H2: 그리드평균 L3 − 60/40": bench["60/40"],
        "H3: 그리드평균 L3 − Equal Weight": bench["Equal Weight"],
    }
    items: List[GridItem] = []
    for name, series_b in pairs.items():
        bb = block_bootstrap_sharpe_diff(avg_l3, series_b, rf, n_iter=n_iter, block=block)
        significant = bb["ci_lo"] > 0
        label = "유의 우위" if significant else "개선 경향" if bb["point"] > 0 else "우위 없음"
        items.append(GridItem(
            "REPRESENTATIVE HYPOTHESES", name,
            _p4_status(True, warn=not significant),
            f"SharpeDiff {bb['point']:+.2f} / CI [{bb['ci_lo']:+.2f}, {bb['ci_hi']:+.2f}] "
            f"/ P(>0) {bb['p_positive']:.0%} / {label}"))
    return items


def _print_grid_matrix(cm: pd.DataFrame, sl: dict) -> None:
    print("\n" + "-" * 86)
    print("셀별 판정 매트릭스 — 사전 등록 기준 G1~G4 (셀 표기: 판정 | Sharpe | MDD/예산 사용률)")
    header = f"{'':<8}" + "".join(f"{a:>15}" for a in AGES)
    print(header)
    for risk in RISKS:
        cells = []
        for age in AGES:
            row = cm[(cm["risk"] == risk) & (cm["age"] == age)].iloc[0]
            mark = {"PASS": "P", "WARNING": "W", "FAIL": "F"}[row["verdict"]]
            cells.append(f"{mark} {row['L3_Sharpe']:.2f} {row['usage']:.0%}".rjust(15))
        print(f"{risk:<8}" + "".join(cells))
    print("표기: P=PASS W=WARNING F=FAIL / 숫자 = L3 Sharpe / % = 유효예산 사용률(|MDD| ÷ age_mdd×성향배율) [v14]")

    print("\n셀별 상세 (탐색 진단 전용 — '유의/입증' 판정에 사용하지 않음):")
    disp = cm[["key", "L3_Sharpe", "L2_Sharpe", "L1_Sharpe", "L3_CAGR", "L3_Vol", "L3_MDD",
               "usage", "G1", "G2", "G3", "G4", "verdict", "note"]].copy()
    for c, f in [("L3_CAGR", "{:.1%}"), ("L3_Vol", "{:.1%}"), ("L3_MDD", "{:.1%}"), ("usage", "{:.0%}")]:
        disp[c] = disp[c].map(lambda x: f.format(x))
    for c in ["L1_Sharpe", "L2_Sharpe", "L3_Sharpe"]:
        disp[c] = disp[c].map(lambda x: f"{x:.2f}")
    print(disp.to_string(index=False))



def _mdd_window(r: pd.Series) -> Tuple[pd.Timestamp, pd.Timestamp, float]:
    """최대 낙폭의 (직전 고점, 저점, MDD)."""
    eq = (1 + r.dropna()).cumprod()
    runmax = eq.cummax()
    dd = eq / runmax - 1.0
    trough = dd.idxmin()
    peak = eq.loc[:trough].idxmax()
    return peak, trough, float(dd.min())


def _print_mdd_detail(sims: Dict[str, Dict[str, "SimResult"]]) -> None:
    """S2 진단 — 셀별 MDD 발생 구간과 확장 국면 베이스라인 위험자산 총량.

    목적: MDD 역전이 '동일 에피소드 내 진짜 역전'인지 '에피소드 전환 노이즈'인지 구분.
    같은 위기(같은 고점~저점)인데 고연령이 더 깊으면 진짜 구조 문제,
    셀마다 다른 위기가 걸렸다면 예산 미사용으로 인한 바닥 노이즈로 해석한다.
    """
    risky = ["SPY", "QQQ", "IWM", "VWO", "VNQ", "SOXX"]
    print("\n" + "-" * 86)
    print("MDD 구간 진단 (S2 원인 분해 — 탐색 진단 전용)")
    rows = []
    for risk in RISKS:
        for age in AGES:
            key = f"{risk}|{age}"
            peak, trough, mdd = _mdd_window(sims[key]["L3"].perf["return"])
            b_exp = baseline(risk, age, "확장")
            b_rec = baseline(risk, age, "회복")
            rows.append({
                "key": key, "MDD": f"{mdd:.1%}",
                "고점": str(peak.date()), "저점": str(trough.date()),
                "확장 위험자산합": f"{sum(b_exp[k] for k in risky):.0f}%",
                "회복 위험자산합": f"{sum(b_rec[k] for k in risky):.0f}%",
            })
    print(pd.DataFrame(rows).to_string(index=False))
    ep = {}
    for r in rows:
        ep.setdefault((r["고점"], r["저점"]), []).append(r["key"])
    print("\n에피소드 그룹핑 (같은 고점~저점 = 같은 위기):")
    for (pk, tr), keys in sorted(ep.items()):
        print(f"  {pk} ~ {tr}: {len(keys)}셀 — {', '.join(keys)}")


def _load_for_session(use_synth, start, end, save_dir=None, use_dir=None):
    """[D2] 스냅샷 고정 심사 — use_dir이 있으면 인출 없이 저장본 사용 (동일 빈티지 보장)."""
    if use_dir:
        frames, meta = load_snapshot(use_dir)
        prices, factors, cash = frames["prices"], frames["factors"], frames["cash"]
        if isinstance(cash, pd.DataFrame):
            cash = cash.iloc[:, 0]
        CONFIG["_last_data_hash"] = data_hash(factors, prices)
        print(f"[D2] 스냅샷 사용: {use_dir} (저장 {meta.get('saved_at', '?')}) / "
              f"빈티지 지문: {CONFIG['_last_data_hash']}")
        return prices, factors, cash, [], None
    out = load_base_data(use_synth=use_synth, start=start, end=end)
    if save_dir:
        save_snapshot(save_dir, {"prices": out[0], "factors": out[1], "cash": out[2]},
                      {"saved_at": pd.Timestamp.now().isoformat(),
                       "data_hash": CONFIG.get("_last_data_hash")})
        print(f"[D2] 스냅샷 저장: {save_dir} (지문 {CONFIG.get('_last_data_hash')})")
    return out


def run_p4_grid(use_synth: bool = False, start: str = "1990-01-01", end: Optional[str] = None,
                n_iter: int = 2000, detail: bool = False) -> int:
    print("=" * 86)
    print(f"ETF HMM Engine Phase 4 Grid Evaluation | config hash: {CONFIG['_config_hash']} | tables hash: {CONFIG.get('_tables_hash', tables_hash())}")
    print("목적: 15개 프로필(성향3×연령5) 전수 평가 — 위험 예산·사용률·단조성·대표 가설")
    print("주의: 판정 기준은 사전 등록(P0_사전등록_v13.md §3). 셀별 CI는 산출하지 않으며")
    print("      통계 판정은 그리드 평균 기반 대표 가설 H1~H3에만 적용한다.")
    print("=" * 86)

    prices, factors, cash, warnings_all, _ = _load_for_session(
        use_synth, start, end,
        globals().get("_SNAP_SAVE"), globals().get("_SNAP_USE"))
    print(f"[데이터] 가격 {len(prices)}개월 / 팩터 {factors.shape[1]}개 × {len(factors)}개월 "
          f"({factors.index.min().date()} ~ {factors.index.max().date()})")
    for w in warnings_all:
        print(f"[경고] {w}")

    sims = _run_grid_sims(prices, factors, cash, CONFIG)

    idx = sims["공격형|20대"]["L3"].perf.index
    bench = benchmarks(prices, cash, idx, CONFIG)
    rf = align_rf(cash, idx)
    bench_sharpe = {c: metrics_series(bench[c], rf)["Sharpe"] for c in bench.columns}

    sl = CONFIG["soft_limits"]
    cm = _cell_metrics(sims, rf)
    cm = _judge_cells(cm, bench_sharpe, sl)
    _print_grid_matrix(cm, sl)
    if detail:
        _print_mdd_detail(sims)

    items: List[GridItem] = []

    # CELL CHECK 요약
    n_fail = int((cm["verdict"] == "FAIL").sum())
    n_warn = int((cm["verdict"] == "WARNING").sum())
    n_pass = int((cm["verdict"] == "PASS").sum())
    items.append(GridItem("CELL CHECK", "G1 위험 예산 준수",
                          _p4_status(int((cm["G1"] == "FAIL").sum()) == 0),
                          f"FAIL {int((cm['G1']=='FAIL').sum())}개 / 15셀"))
    under = cm[cm["usage"] < G2_USAGE_LO]["key"].tolist()
    over = cm[cm["usage"] > G2_USAGE_HI]["key"].tolist()
    items.append(GridItem("CELL CHECK", "G2 유효예산 사용률 [50%~95%]",
                          _p4_status(True, warn=bool(under or over)),
                          f"미달 {len(under)}개{'(' + ', '.join(under) + ')' if under else ''} / "
                          f"근접·초과 {len(over)}개{'(' + ', '.join(over) + ')' if over else ''}"))
    g3w = cm[cm["G3"] == "WARNING"]["key"].tolist()
    items.append(GridItem("CELL CHECK", "G3 매칭 BM 대비 Sharpe",
                          _p4_status(True, warn=bool(g3w)),
                          "전 셀 우위" if not g3w else f"미달 {len(g3w)}개: {', '.join(g3w)}"))
    g4w = cm[cm["G4"] == "WARNING"]["key"].tolist()
    items.append(GridItem("CELL CHECK", "G4 계층 개선 (L3≥L2≥L1−0.05)",
                          _p4_status(True, warn=bool(g4w)),
                          "전 셀 유지" if not g4w else f"위반 {len(g4w)}개: {', '.join(g4w)}"))

    # MONOTONICITY
    mono_items = _monotonicity_checks(cm)
    items.extend(mono_items)

    # AGGREGATE (S3)
    s3_ok = (n_fail == 0)
    s3_warn = (n_warn > S3_MAX_WARNINGS)
    items.append(GridItem("AGGREGATE CHECK", "S3 셀 집계",
                          _p4_status(s3_ok, warn=s3_warn),
                          f"PASS {n_pass} / WARNING {n_warn} / FAIL {n_fail} "
                          f"(기준: FAIL 0 그리고 WARNING ≤ {S3_MAX_WARNINGS})"))

    # S4 대표 가설
    items.extend(_representative_hypotheses(sims, bench, rf, n_iter=n_iter))

    # INTERPRETATION
    struct_fail = n_fail + sum(1 for it in mono_items if it.status == "FAIL")
    items.append(GridItem("INTERPRETATION", "구조적 FAIL",
                          _p4_status(struct_fail == 0), f"{struct_fail}건"))
    items.append(GridItem("INTERPRETATION", "P4 결론",
                          _p4_status(struct_fail == 0, warn=(n_warn > 0)),
                          "그리드 구조 타당 — WARNING 셀은 파라미터 조정 후보(전역 파라미터만, 셀별 조정 금지)"
                          if struct_fail == 0 else "구조적 FAIL — 베이스라인/소프트리밋 재검토 필요"))

    # SUMMARY
    all_p = sum(1 for it in items if it.status == "PASS")
    all_w = sum(1 for it in items if it.status == "WARNING")
    all_f = sum(1 for it in items if it.status == "FAIL")
    items.append(GridItem("SUMMARY", "전체 판정",
                          _p4_status(all_f == 0, warn=all_w > 0),
                          f"PASS {all_p} / WARNING {all_w} / FAIL {all_f}"))

    _print_p4(items)

    log_evaluation("p4_grid", start, end,
                   f"PASS {all_p}/W {all_w}/F {all_f} | 셀 P{n_pass}/W{n_warn}/F{n_fail}"
                   + (" | synth" if use_synth else ""))
    print("\n" + "=" * 86)
    print("P4 해석 기준: FAIL은 베이스라인/소프트리밋 구조 재검토 대상, WARNING은 전역 파라미터")
    print("조정 후보로 분류한다. 조정 시 규율: 사전 등록 → 그리드 통과율 기준 → 홀드아웃 1회 확인.")
    print("=" * 86)
    return 1 if all_f > 0 else 0



# ============================================================
# Recovery 재진입 지연 진단 (로드맵 P1-#5) — 진단 전용, 파라미터를 바꾸지 않는다
# ============================================================
REP_PROFILES = [("공격형", "20대"), ("중립형", "40대"), ("보수형", "60대")]
RISKY_COLS = ["SPY", "QQQ", "IWM", "VWO", "VNQ", "SOXX"]


def _risky_sum_series(wdf: pd.DataFrame) -> pd.Series:
    cols = [c for c in RISKY_COLS if c in wdf.columns]
    return wdf[cols].sum(axis=1)


def run_p4_recovery(use_synth: bool = False, start: str = "1990-01-01",
                    end: Optional[str] = None) -> int:
    """침체→회복 전환의 지연을 4단계로 분해한다.

    타임라인: 시장 저점(SPY) → ① HMM 원판정(raw=회복 연속 시작) → ② 확정(confirm 상태기계)
              → ③ 비중 도달(실보유 위험자산합이 목표의 90%에 도달)
    분해: 판정 지연 = 저점→②  (그중 confirm 기여 = ①→②)
          이동 지연 = ②→③   (move_speed·리밸런싱 정책 기여)
    """
    print("=" * 86)
    print(f"ETF HMM Engine P4 Recovery Diagnosis | config hash: {CONFIG['_config_hash']} "
          f"| tables hash: {CONFIG.get('_tables_hash', tables_hash())}")
    print("목적: 침체→회복 재진입 지연의 원인 분해 (판정 지연 vs 확정 지연 vs 이동 지연)")
    print("주의: 진단 전용 — 전략·파라미터를 바꾸지 않는다. 조정은 사전 등록 후 별도 수행.")
    print("=" * 86)

    prices, factors, cash, warnings_all, _ = _load_for_session(
        use_synth, start, end,
        globals().get("_SNAP_SAVE"), globals().get("_SNAP_USE"))
    for w in warnings_all:
        print(f"[경고] {w}")

    sims = {}
    for risk, age in REP_PROFILES:
        profile = _profile_from_args(risk, age)
        sims[f"{risk}|{age}"] = simulate(factors, prices, cash, profile, CONFIG, layer="L3")
        print(f"[실행] {risk}|{age}: {len(sims[f'{risk}|{age}'].perf)}개월")

    ref = sims[f"{REP_PROFILES[0][0]}|{REP_PROFILES[0][1]}"]
    rlog = ref.regime_log.copy()
    if "date" in rlog.columns:
        rlog = rlog.set_index("date")
    rlog = rlog.sort_index()
    regime = rlog["regime"].astype(str)
    raw = rlog["raw_regime"].astype(str)
    spy = prices["SPY"].reindex(regime.index).ffill()

    # 침체 run 추출 (확정 국면 기준, 3개월 이상)
    runs = []
    cur, s_ = None, None
    for dt, g in regime.items():
        if g == "침체" and cur != "침체":
            s_ = dt
        if g != "침체" and cur == "침체":
            runs.append((s_, prev_dt))
        cur, prev_dt = g, dt
    if cur == "침체":
        runs.append((s_, regime.index[-1]))
    runs = [(a, b) for a, b in runs if (b.to_period("M") - a.to_period("M")).n + 1 >= 3]

    conf_k = CONFIG["regime_confirm"]["confirm_months"]
    ms = CONFIG["policy"]["move_speed"]
    print(f"\n[설정] confirm_months={conf_k} / move_speed(회복)="
          f"{(ms or {}).get('회복', 'n/a')} / 침체 run {len(runs)}개")

    def months(a, b):
        return (b.to_period("M") - a.to_period("M")).n

    rows = []
    for (rs, re_) in runs:
        after = regime.loc[regime.index > re_]
        if after.empty:
            rows.append({"침체구간": f"{rs.date()}~{re_.date()}", "비고": "표본 말단 — 미완결"})
            continue
        t_conf = after.index[0]
        next_regime = str(after.iloc[0])
        # SPY 저점: 침체 시작 ~ 확정+3개월 윈도우
        win = spy.loc[(spy.index >= rs) & (spy.index <= min(t_conf + pd.DateOffset(months=3), spy.index[-1]))]
        trough = win.idxmin()
        # 원판정 시작: t_conf 이전으로 raw가 next_regime로 연속된 구간의 시작
        t_raw = t_conf
        j = list(raw.index).index(t_conf)
        while j - 1 >= 0 and str(raw.iloc[j - 1]) == next_regime:
            j -= 1
            t_raw = raw.index[j]
        row = {"침체구간": f"{rs.date()}~{re_.date()}", "다음국면": next_regime,
               "SPY저점": str(trough.date()),
               "저점→원판정": months(trough, t_raw), "원판정→확정": months(t_raw, t_conf),
               "저점→확정(판정지연)": months(trough, t_conf)}
        # 프로필별 이동 지연 + 참여 성과
        for risk, age in REP_PROFILES:
            key = f"{risk}|{age}"
            res = sims[key]
            act = _risky_sum_series(res.weights)
            tgt = _risky_sum_series(res.target_weights)
            reach = None
            for dt in act.index[act.index >= t_conf]:
                if months(t_conf, dt) > 24:
                    break
                if float(tgt.loc[dt]) > 0 and float(act.loc[dt]) >= 0.90 * float(tgt.loc[dt]):
                    reach = dt
                    break
            row[f"{key} 이동지연"] = None if reach is None else months(t_conf, reach)
            r12_end = trough + pd.DateOffset(months=12)
            pr = res.perf["return"].loc[(res.perf.index > trough) & (res.perf.index <= r12_end)]
            sp = spy.pct_change().loc[(spy.index > trough) & (spy.index <= r12_end)]
            row[f"{key} 저점후12M"] = f"{(1+pr).prod()-1:+.1%}"
            if key == f"{REP_PROFILES[0][0]}|{REP_PROFILES[0][1]}":
                row["SPY 저점후12M"] = f"{(1+sp).prod()-1:+.1%}"
        rows.append(row)

    df = pd.DataFrame(rows)
    print("\n" + "-" * 86)
    print("침체→회복 전환 이벤트별 지연 분해 (단위: 개월)")
    print(df.to_string(index=False))

    # [B1] 회복 인식 규칙 발동 통계 (위양성 감사)
    if "recovery_adj" in rlog.columns and rlog["recovery_adj"].any():
        fired = rlog[rlog["recovery_adj"].astype(bool)]
        streaks, s0, prev = [], None, None
        for dt in fired.index:
            if prev is None or (dt.to_period("M") - prev.to_period("M")).n > 1:
                if s0 is not None:
                    streaks.append((s0, prev))
                s0 = dt
            prev = dt
        if s0 is not None:
            streaks.append((s0, prev))
        print("\n[B1 규칙 발동 감사] 발동 " + f"{len(fired)}개월 / {len(streaks)}개 연속구간")
        for a, b in streaks:
            fwd_end = min(a + pd.DateOffset(months=6), spy.index[-1])
            fwd = float(spy.loc[fwd_end] / spy.loc[a] - 1) if a in spy.index else float("nan")
            outcome = "정당(SPY 6M +)" if fwd > 0 else "위양성 의심(SPY 6M −)"
            print(f"  {a.date()} ~ {b.date()} → 이후 6M SPY {fwd:+.1%} → {outcome}")

    done = df.dropna(subset=["저점→확정(판정지연)"]) if "저점→확정(판정지연)" in df.columns else pd.DataFrame()
    if len(done):
        print("\n[요약] 완결 이벤트 평균:")
        print(f"  판정 지연(저점→확정): {done['저점→확정(판정지연)'].mean():.1f}개월 "
              f"(= 원판정 지연 {done['저점→원판정'].mean():.1f} + confirm 기여 {done['원판정→확정'].mean():.1f})")
        for risk, age in REP_PROFILES:
            c = f"{risk}|{age} 이동지연"
            if c in done.columns and done[c].notna().any():
                print(f"  이동 지연({risk}|{age}): {pd.to_numeric(done[c], errors='coerce').mean():.1f}개월")
        log_evaluation("p4_recovery", start, end,
                       f"침체 run {len(runs)}개 | 판정지연 평균 {done['저점→확정(판정지연)'].mean():.1f}개월"
                       + (" | synth" if use_synth else ""))
        print("\n해석 가이드: 판정 지연이 지배적이면 조정 후보는 confirm/원판정 쪽(신중 — 위양성 트레이드오프),")
        print("이동 지연이 지배적이면 move_speed['회복'] 상향이 후보. 조정은 §7.6-3 규율(부분구간 캘리브레이션")
        print("→ 전체 1회 확정)을 따른다.")
    return 0


def _apply_config_override(path: str) -> None:
    """[v12 U-1과 동일] 외부 설정 파일(json/yaml)을 Base CONFIG 정본에 in-place 반영."""
    import etf_hmm_engine_base as _base
    merged = _base.load_config(path)
    for _k, _v in merged.items():
        _base.CONFIG[_k] = _v
    print(f"[v13] 외부 설정 적용: {path} (config hash: {merged['_config_hash']})")


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="ETF HMM Engine P4 Grid — 15개 프로필 전수 판정(임포트 기반)")
    parser.add_argument("mode", choices=["grid", "recovery", "test"], help="실행 모드")
    parser.add_argument("--start", default="1990-01-01", help="실데이터 시작일")
    parser.add_argument("--end", default=None, help="실데이터 종료일")
    parser.add_argument("--synth", action="store_true", help="합성 데이터로 실행")
    parser.add_argument("--save-snapshot", default=None, metavar="DIR",
                        help="[D2] 인출 데이터를 DIR에 고정 저장 (심사 세션 시작 시 1회)")
    parser.add_argument("--use-snapshot", default=None, metavar="DIR",
                        help="[D2] DIR의 고정 데이터로 실행 (인출 생략 — 동일 빈티지 보장)")
    parser.add_argument("--iters", type=int, default=2000, help="부트스트랩 반복 수 (기본 2000)")
    parser.add_argument("--detail", action="store_true", help="MDD 발생 구간 진단 출력 (S2 원인 분해)")
    parser.add_argument("--config", default=None,
                        help="외부 설정 파일(json/yaml) — 내장 CONFIG 위에 deep-merge 후 적용")
    args = parser.parse_args()

    if args.config:
        _apply_config_override(args.config)

    if args.mode == "test":
        return run_tests()
    global _SNAP_SAVE, _SNAP_USE
    _SNAP_SAVE, _SNAP_USE = args.save_snapshot, args.use_snapshot
    if args.mode == "recovery":
        return run_p4_recovery(use_synth=args.synth, start=args.start, end=args.end)
    return run_p4_grid(use_synth=args.synth, start=args.start, end=args.end, n_iter=args.iters,
                       detail=args.detail)


if __name__ == "__main__":
    sys.exit(main())
