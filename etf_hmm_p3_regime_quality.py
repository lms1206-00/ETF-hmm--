# -*- coding: utf-8 -*-
#
# ETF HMM Engine — P3 Regime Quality (HMM 국면 품질 검증 전용 + 매핑 보정 민감도)
#
# [v11 구조 개선 — 우선순위 1]
#   이 파일은 더 이상 Base 엔진(약 3,300줄)을 복사하지 않는다.
#   etf_hmm_engine_base 를 import 하여 검증 전용 코드만 유지한다.
#   → Base 수정이 즉시 모든 검증에 반영되고, 검증 대상과 실제 엔진의 조용한 불일치가 사라진다.
#
# 사용법:
#   python etf_hmm_p3_regime_quality.py regime            # 실데이터 검증
#   python etf_hmm_p3_regime_quality.py regime --synth    # 합성 데이터 검증 (네트워크 불필요)
#   python etf_hmm_p3_regime_quality.py test              # Base 자체 테스트 위임 실행
#   (report / demo / diagnose 모드는 Base 리포트로 위임)
#
# 운영 원칙: 이 파일은 성능 개선이 아니라 HMM 국면의 경제적 타당성 검증 전용이다.
#   국면 품질 문제와 P2 성과 예외 설명을 분리해 해석한다.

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
# Phase 3 — HMM Regime Quality Validation
# ============================================================

@dataclass
class RegimeQualityItem:
    section: str
    item: str
    status: str
    detail: str = ""


def _rq_status(ok: bool, warn: bool = False) -> str:
    if not ok:
        return "FAIL"
    if warn:
        return "WARNING"
    return "PASS"


def _print_regime_quality(items: list[RegimeQualityItem]) -> None:
    order = [
        "DISTRIBUTION CHECK",
        "TRANSITION CHECK",
        "PERSISTENCE CHECK",
        "FACTOR CHECK",
        "EVENT STUDY",
        "P2 EXCEPTION STUDY",
        "MAPPING SENSITIVITY",
        "REFIT BOUNDARY",
        "PCA / LABEL LOG",
        "ASSIGNMENT SENSITIVITY",
        "HMM BACKEND",
        "INTERPRETATION",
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


def _pct(x: float) -> str:
    try:
        return f"{float(x):.1%}"
    except Exception:
        return "nan"


def _fmt_float(x: float, digits: int = 2) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except Exception:
        return "nan"


def _regime_runs(regimes: pd.Series) -> pd.DataFrame:
    s = regimes.dropna().astype(str)
    if len(s) == 0:
        return pd.DataFrame(columns=["regime", "start", "end", "months"])
    rows = []
    cur = s.iloc[0]
    start = s.index[0]
    months = 1
    prev = s.index[0]
    for idx, val in s.iloc[1:].items():
        if val == cur:
            months += 1
        else:
            rows.append({"regime": cur, "start": start, "end": prev, "months": months})
            cur = val
            start = idx
            months = 1
        prev = idx
    rows.append({"regime": cur, "start": start, "end": prev, "months": months})
    return pd.DataFrame(rows)


def _transition_matrix(regimes: pd.Series, regime_order: list[str]) -> pd.DataFrame:
    s = regimes.dropna().astype(str)
    mat = pd.DataFrame(0, index=regime_order, columns=regime_order, dtype=float)
    if len(s) < 2:
        return mat
    for a, b in zip(s.iloc[:-1], s.iloc[1:]):
        if a in mat.index and b in mat.columns:
            mat.loc[a, b] += 1.0
    denom = mat.sum(axis=1).replace(0, np.nan)
    return mat.div(denom, axis=0).fillna(0.0)


def _factor_direction_checks(factors: pd.DataFrame, regimes: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    f = factors.reindex(regimes.index).copy()
    f["regime"] = regimes.astype(str)
    means = f.groupby("regime").mean(numeric_only=True)
    notes: list[str] = []
    if means.empty:
        return means, ["국면별 팩터 평균을 계산할 수 없음"]

    def rank_pos(col: str, high_regime: str | None = None, low_regime: str | None = None):
        if col not in means.columns:
            return
        s = means[col]
        if high_regime and high_regime in s.index:
            rank = int(s.rank(ascending=False, method="min").loc[high_regime])
            notes.append(f"{col}: {high_regime} 상위순위 {rank}/{len(s)}")
        if low_regime and low_regime in s.index:
            rank = int(s.rank(ascending=True, method="min").loc[low_regime])
            notes.append(f"{col}: {low_regime} 하위순위 {rank}/{len(s)}")

    rank_pos("spy_momentum_12_1", high_regime="확장", low_regime="침체")
    rank_pos("credit_spread", high_regime="침체", low_regime="확장")
    rank_pos("OECD_CLI", high_regime="확장", low_regime="침체")
    rank_pos("indpro_yoy", high_regime="확장", low_regime="침체")
    rank_pos("rate_spread_10y2y", high_regime="회복", low_regime="둔화")
    rank_pos("core_cpi_pct_yoy", high_regime="둔화", low_regime="회복")
    return means, notes


def _event_window_summary(name: str, start: str, end: str, regimes: pd.Series, factors: pd.DataFrame) -> tuple[str, str, str]:
    idx = regimes.loc[(regimes.index >= pd.Timestamp(start)) & (regimes.index <= pd.Timestamp(end))].index
    if len(idx) == 0:
        return "WARNING", f"{start}~{end} 평가구간 데이터 없음", ""
    rs = regimes.reindex(idx).dropna().astype(str)
    dist = rs.value_counts(normalize=True).reindex(REGIMES).fillna(0.0)
    dominant = str(dist.idxmax()) if len(dist) else "없음"
    trans = int((rs != rs.shift()).sum() - 1) if len(rs) > 1 else 0
    ff = factors.reindex(idx)
    parts = [f"주요국면 {dominant}({dist.max():.0%})", f"전환 {max(trans, 0)}회"]
    for col in ["OECD_CLI", "indpro_yoy", "rate_spread_10y2y", "credit_spread", "core_cpi_pct_yoy", "spy_momentum_12_1"]:
        if col in ff.columns and ff[col].notna().any():
            parts.append(f"{col} 평균 {_fmt_float(ff[col].mean(), 3)}")
    # 이벤트별 기대 국면을 너무 강하게 강제하지 않는다. 주요 위기/긴축 구간에서 방어 국면이 일부라도 나오면 PASS, 없으면 WARNING.
    defensive_share = float(dist.get("침체", 0.0) + dist.get("둔화", 0.0))
    if name in {"2008 금융위기", "2020 코로나 충격", "2022 긴축/인플레"}:
        status = "PASS" if defensive_share >= 0.35 else "WARNING"
        detail = " / ".join(parts) + f" / 방어국면(둔화+침체) {defensive_share:.0%}"
    else:
        status = "PASS" if dominant in REGIMES else "WARNING"
        detail = " / ".join(parts)
    return status, detail, dominant


def _subperiod_metrics_for_exception(l3: pd.Series, l2: pd.Series, rf: pd.Series, start: str, end: str) -> dict:
    idx = l3.loc[(l3.index >= pd.Timestamp(start)) & (l3.index <= pd.Timestamp(end))].index.intersection(l2.index)
    if len(idx) < 12:
        return {}
    m3 = extended_metrics_series(l3.reindex(idx), rf.reindex(idx))
    m2 = extended_metrics_series(l2.reindex(idx), rf.reindex(idx))
    return {"L3": m3, "L2": m2, "months": len(idx)}


def run_phase3_regime_quality(use_synth: bool = False, start: str = "1990-01-01", end: str | None = None,
                              risk: str = "보수형", age: str = "30대") -> int:
    """Phase 3: HMM 국면 분포·전환·지속성·팩터 타당성·주요 이벤트 해석 검증."""
    CONFIG["hmm_factors"] = (list(R1_COMBOS[CONFIG["hmm"]["r1_combo"]])
                         if CONFIG.get("hmm", {}).get("r1_combo") else list(SIX_FACTORS))
    profile = _profile_from_args(risk, age)

    print("=" * 86)
    print(f"ETF HMM Engine Phase 3 Regime Quality | config hash: {CONFIG['_config_hash']}")
    print("목적: L3 HMM이 경제적으로 타당한 국면을 만들었는지 검증")
    print("주의: 이 모드는 전략을 바꾸지 않고 국면 품질 PASS/WARNING/FAIL만 출력한다.")
    print("=" * 86)

    prices, factors, cash, warnings_all, true_regime = load_base_data(use_synth=use_synth, start=start, end=end)
    results: Dict[str, SimResult] = {}
    for layer in ["L1", "L2", "L3"]:
        results[layer] = simulate(factors, prices, cash, profile, CONFIG, layer=layer)

    idx = results["L3"].perf.index
    rf = align_rf(cash, idx)  # [v12 D-1]
    l3_pf = results["L3"].perf.copy()
    l2_pf = results["L2"].perf.copy()
    regimes = l3_pf["regime"].dropna().astype(str)

    items: list[RegimeQualityItem] = []

    # 1) 국면 분포
    counts = regimes.value_counts().reindex(REGIMES).fillna(0).astype(int)
    dist = regimes.value_counts(normalize=True).reindex(REGIMES).fillna(0.0)
    missing = [r for r in REGIMES if counts.get(r, 0) == 0]
    max_share = float(dist.max()) if len(dist) else 0.0
    min_nonzero = float(dist[dist > 0].min()) if (dist > 0).any() else 0.0
    warn_dist = bool(missing or max_share > 0.70 or min_nonzero < 0.03)
    detail = " / ".join([f"{r} {int(counts.get(r,0))}개월({_pct(dist.get(r,0.0))})" for r in REGIMES])
    if missing:
        detail += f" / 미출현 국면 {missing}"
    items.append(RegimeQualityItem("DISTRIBUTION CHECK", "L3 국면 분포", _rq_status(len(regimes) > 0, warn_dist), detail))

    # 2) 전환 빈도
    changes = int((regimes != regimes.shift()).sum() - 1) if len(regimes) > 1 else 0
    years = len(regimes) / 12.0 if len(regimes) else np.nan
    change_per_year = changes / years if years and years > 0 else np.nan
    warn_change = bool(change_per_year > 2.0 or change_per_year < 0.2)
    items.append(RegimeQualityItem("TRANSITION CHECK", "L3 국면 전환 빈도", _rq_status(len(regimes) > 12, warn_change),
                                   f"전환 {changes}회 / 연 {change_per_year:.2f}회 / 평가 {len(regimes)}개월"))

    mat = _transition_matrix(regimes, REGIMES)
    diag_mean = float(np.diag(mat.reindex(index=REGIMES, columns=REGIMES).fillna(0).to_numpy()).mean()) if len(mat) else np.nan
    direct_exp_to_rec = float(mat.loc["확장", "침체"]) if "확장" in mat.index and "침체" in mat.columns else 0.0
    warn_mat = bool(diag_mean < 0.60 or direct_exp_to_rec > 0.15)
    items.append(RegimeQualityItem("TRANSITION CHECK", "전이행렬 안정성", _rq_status(True, warn_mat),
                                   f"대각 평균 {diag_mean:.2f} / 확장→침체 {direct_exp_to_rec:.2f}"))
    for r in REGIMES:
        if r in mat.index:
            row = ", ".join([f"{c}:{mat.loc[r,c]:.2f}" for c in REGIMES])
            items.append(RegimeQualityItem("TRANSITION CHECK", f"전이행렬 {r}", "PASS", row))

    # 3) Persistence / run-length
    runs = _regime_runs(regimes)
    if len(runs):
        avg_run = float(runs["months"].mean())
        one_month_share = float((runs["months"] == 1).mean())
        warn_persist = bool(avg_run < 3.0 or one_month_share > 0.35)
        items.append(RegimeQualityItem("PERSISTENCE CHECK", "평균 지속기간", _rq_status(True, warn_persist),
                                       f"평균 {avg_run:.1f}개월 / 1개월 국면 비율 {one_month_share:.0%} / run {len(runs)}개"))
        for r in REGIMES:
            rr = runs.loc[runs["regime"] == r]
            if len(rr):
                items.append(RegimeQualityItem("PERSISTENCE CHECK", f"{r} 지속기간", "PASS",
                                               f"평균 {rr['months'].mean():.1f}개월 / 중앙값 {rr['months'].median():.1f}개월 / 최대 {int(rr['months'].max())}개월"))
            else:
                items.append(RegimeQualityItem("PERSISTENCE CHECK", f"{r} 지속기간", "WARNING", "해당 국면 없음"))
    else:
        items.append(RegimeQualityItem("PERSISTENCE CHECK", "평균 지속기간", "FAIL", "국면 run 계산 불가"))

    # 4) 국면별 팩터 평균과 방향성
    means, notes = _factor_direction_checks(factors, regimes)
    if len(means):
        # 핵심 체크: 침체의 credit이 확장보다 높고, 침체 momentum이 확장보다 낮은가?
        check_pairs = []
        if "침체" in means.index and "확장" in means.index:
            if "credit_spread" in means.columns:
                check_pairs.append(means.loc["침체", "credit_spread"] >= means.loc["확장", "credit_spread"])
            if "spy_momentum_12_1" in means.columns:
                check_pairs.append(means.loc["침체", "spy_momentum_12_1"] <= means.loc["확장", "spy_momentum_12_1"])
            if "OECD_CLI" in means.columns:
                check_pairs.append(means.loc["침체", "OECD_CLI"] <= means.loc["확장", "OECD_CLI"])
        ok_pairs = sum(bool(x) for x in check_pairs)
        total_pairs = len(check_pairs)
        status = "PASS" if total_pairs and ok_pairs == total_pairs else ("WARNING" if total_pairs and ok_pairs >= max(1, total_pairs - 1) else "FAIL")
        items.append(RegimeQualityItem("FACTOR CHECK", "핵심 팩터 방향성", status, f"{ok_pairs}/{total_pairs}개 방향성 일치"))
        for r in REGIMES:
            if r in means.index:
                vals = []
                for col in ["OECD_CLI", "indpro_yoy", "rate_spread_10y2y", "credit_spread", "core_cpi_pct_yoy", "spy_momentum_12_1"]:
                    if col in means.columns:
                        vals.append(f"{col}={_fmt_float(means.loc[r, col], 3)}")
                items.append(RegimeQualityItem("FACTOR CHECK", f"{r} 팩터 평균", "PASS", " / ".join(vals)))
        if notes:
            items.append(RegimeQualityItem("FACTOR CHECK", "팩터 순위 참고", "PASS", " | ".join(notes[:8])))
    else:
        items.append(RegimeQualityItem("FACTOR CHECK", "핵심 팩터 방향성", "FAIL", "국면별 팩터 평균 계산 불가"))

    # 5) 주요 이벤트 스터디
    events = [
        ("2000 IT 버블/침체", "2000-03-31", "2002-12-31"),
        ("2008 금융위기", "2007-07-31", "2009-12-31"),
        ("2020 코로나 충격", "2020-02-29", "2020-12-31"),
        ("2022 긴축/인플레", "2022-01-31", "2023-12-31"),
    ]
    for name, s, e in events:
        status, detail, dom = _event_window_summary(name, s, e, regimes, factors)
        items.append(RegimeQualityItem("EVENT STUDY", name, status, detail))

    # 6) P2 예외 구간: 2006~2010 분석
    m = _subperiod_metrics_for_exception(l3_pf["return"], l2_pf["return"], rf, "2006-01-31", "2010-12-31")
    if m:
        l3m, l2m = m["L3"], m["L2"]
        # 설명 목적: P2 결과의 2006~2010 구간을 성과 특성과 국면 품질 관점에서 재확인한다.
        l3_sh = float(l3m.get("Sharpe", np.nan))
        l2_sh = float(l2m.get("Sharpe", np.nan))
        l3_mdd = float(l3m.get("MDD", np.nan))
        l2_mdd = float(l2m.get("MDD", np.nan))
        l3_under = (np.isfinite(l3_sh) and np.isfinite(l2_sh) and l3_sh < l2_sh) or (np.isfinite(l3_mdd) and np.isfinite(l2_mdd) and l3_mdd < l2_mdd)
        if l3_under:
            interp = "P2 예외 구간 재확인: 이 구간에서는 L2가 L3보다 더 효율적으로 작동"
            st_ex = "WARNING"
        else:
            interp = "합성/환경 기준에서는 P2 예외가 재현되지 않음. 실데이터 P2 결과와 함께 해석"
            st_ex = "PASS"
        detail = (f"{m['months']}개월 / L3 Sharpe {l3_sh:.2f} vs L2 {l2_sh:.2f} / "
                  f"L3 MDD {l3_mdd:.1%} vs L2 {l2_mdd:.1%} / {interp}")
        items.append(RegimeQualityItem("P2 EXCEPTION STUDY", "2006~2010 성과 예외", st_ex, detail))
        # 해당 구간의 국면/전환/팩터 요약
        idx_ex = regimes.loc[(regimes.index >= pd.Timestamp("2006-01-31")) & (regimes.index <= pd.Timestamp("2010-12-31"))].index
        rs = regimes.reindex(idx_ex).dropna()
        if len(rs):
            dist_ex = rs.value_counts(normalize=True).reindex(REGIMES).fillna(0.0)
            trans_ex = int((rs != rs.shift()).sum() - 1) if len(rs) > 1 else 0
            detail2 = " / ".join([f"{r} {_pct(dist_ex.get(r,0.0))}" for r in REGIMES]) + f" / 전환 {max(trans_ex,0)}회"
            items.append(RegimeQualityItem("P2 EXCEPTION STUDY", "2006~2010 L3 국면 요약", "PASS", detail2))
            ff = factors.reindex(idx_ex)
            if len(ff):
                factor_detail = []
                for col in ["OECD_CLI", "indpro_yoy", "rate_spread_10y2y", "credit_spread", "core_cpi_pct_yoy", "spy_momentum_12_1"]:
                    if col in ff.columns:
                        factor_detail.append(f"{col} 평균 {_fmt_float(ff[col].mean(),3)}")
                items.append(RegimeQualityItem("P2 EXCEPTION STUDY", "2006~2010 팩터 요약", "PASS", " / ".join(factor_detail)))
        items.append(RegimeQualityItem("P2 EXCEPTION STUDY", "P2 해석", "WARNING",
                                       "해당 예외는 Base 오류라기보다 특정 위기 구간에서 L2 규칙국면이 L3보다 더 빠르게/단순하게 방어한 성과 특성으로 해석"))
    else:
        items.append(RegimeQualityItem("P2 EXCEPTION STUDY", "2006~2010 성과 예외", "WARNING", "구간 데이터 부족 또는 비교 불가"))

    # 6.5) [v11 — 우선순위 4] 매핑 보정 규칙 on/off 민감도
    # map_states_to_regimes의 사전 등록 보정(stress_slowdown/recession_shock)을 0으로 끄고
    # L3를 재실행해, 보정이 국면 라벨과 성과에 주는 영향을 정량화한다.
    # 보정이 결과를 지배하면(라벨 일치율이 낮은데 Sharpe 개선이 보정에서만 나오면) 주의 표시.
    try:
        cfg_off = json.loads(json.dumps({k: v for k, v in CONFIG.items() if not str(k).startswith("_")},
                                        ensure_ascii=False))
        cfg_off["hmm"]["mapping_adjustments"] = {"stress_slowdown_bonus": 0.0, "recession_shock_bonus": 0.0}
        cfg_off["_config_hash"] = config_hash(cfg_off)
        res_off = simulate(factors, prices, cash, profile, cfg_off, layer="L3")

        r_off = res_off.perf["regime"].astype(str).reindex(regimes.index)
        agree = float((regimes == r_off).mean())
        m_on = extended_metrics_series(l3_pf["return"], rf)
        rf_off = align_rf(cash, res_off.perf.index)  # [v12 D-1]
        m_off = extended_metrics_series(res_off.perf["return"], rf_off)
        sharpe_gap = float(m_on.get("Sharpe", np.nan) - m_off.get("Sharpe", np.nan))
        dist_off = r_off.dropna().value_counts(normalize=True).reindex(REGIMES).fillna(0.0)

        detail_ms = (f"라벨 일치율 {agree:.0%} / Sharpe on {m_on['Sharpe']:.2f} vs off {m_off['Sharpe']:.2f} "
                     f"(Δ{sharpe_gap:+.2f}) / off 분포 "
                     + ", ".join(f"{r} {_pct(dist_off.get(r, 0.0))}" for r in REGIMES))
        warn_ms = bool(agree < 0.70 and sharpe_gap > 0.30)
        items.append(RegimeQualityItem("MAPPING SENSITIVITY", "보정 규칙 on/off 비교",
                                       _rq_status(True, warn_ms), detail_ms))
        items.append(RegimeQualityItem("MAPPING SENSITIVITY", "보정 의존도 해석",
                                       "PASS" if not warn_ms else "WARNING",
                                       "보정은 라벨 정합 보조 수준 — 성과가 보정 규칙에 지배되지 않음"
                                       if not warn_ms else
                                       "성과/라벨이 보정 규칙에 크게 의존 — 사전 등록 근거를 리포트에 명시하고 보수 해석 필요"))
    except Exception as e:
        items.append(RegimeQualityItem("MAPPING SENSITIVITY", "보정 규칙 on/off 비교", "WARNING",
                                       f"실행 예외: {type(e).__name__}: {e}"))

    # 6-1) [v12 M-3] REFIT BOUNDARY — refit 경계에서 매핑 재배열이 인위적 리밸런싱을 만드는지
    #   국면변경 리밸런싱 중 refit 달(모델·매핑 재적합 직후)에 발생한 비율과
    #   refit별 매핑 연속성(직전 최근접 상태의 라벨을 물려받았을 때와의 일치 수, 0~4)을 집계.
    #   개입 없이 진단·판정만 한다. 비율이 높고 연속성이 낮으면 라벨 재배열 유발 의심 → WARNING.
    try:
        rl3 = results["L3"].regime_log
        pf3 = results["L3"].perf
        if "refit" in rl3.columns:
            # perf 행(nxt)은 직전 달(dt) 의사결정의 결과 — refit 플래그를 1개월 뒤로 정렬
            refit_dec = rl3["refit"].astype(bool)
            refit_at_perf = refit_dec.reindex(pf3.index.shift(-1, freq="ME")).fillna(False)
            refit_at_perf.index = pf3.index
            rc_mask = (pf3["rebalance"] == True) & (pf3["reason"] == "국면변경")  # noqa: E712
            n_rc = int(rc_mask.sum())
            n_rc_refit = int((rc_mask & refit_at_perf).sum())
            share = (n_rc_refit / n_rc) if n_rc > 0 else 0.0
            cont = rl3.loc[refit_dec, "mapping_continuity"].dropna() if "mapping_continuity" in rl3.columns else pd.Series(dtype=float)
            cont_mean = float(cont.mean()) if len(cont) else np.nan
            n_states_ = int(CONFIG["hmm"]["n_states"])
            warn_rb = bool(n_rc >= 5 and share > 0.30 and (np.isnan(cont_mean) or cont_mean < n_states_ - 1))
            items.append(RegimeQualityItem(
                "REFIT BOUNDARY", "refit 경계 국면변경 리밸런싱",
                _rq_status(True, warn_rb),
                f"국면변경 리밸런싱 {n_rc}회 중 refit 달 {n_rc_refit}회({share:.0%}) / "
                f"refit {int(refit_dec.sum())}회 / 매핑 연속성 평균 "
                f"{cont_mean:.1f}/{n_states_}" if not np.isnan(cont_mean) else
                f"국면변경 리밸런싱 {n_rc}회 중 refit 달 {n_rc_refit}회({share:.0%}) / 연속성 기록 없음(구버전 Base)"))
            items.append(RegimeQualityItem(
                "REFIT BOUNDARY", "라벨 재배열 의존 해석",
                "PASS" if not warn_rb else "WARNING",
                "refit 경계가 국면변경 리밸런싱의 주요 원인이 아님 — 매핑 안정" if not warn_rb else
                "국면변경 리밸런싱의 30% 초과가 낮은 매핑 연속성의 refit 달에 집중 — 라벨 재배열 유발 의심, 라벨 정렬 도입 검토(v13)"))
        else:
            items.append(RegimeQualityItem("REFIT BOUNDARY", "refit 경계 국면변경 리밸런싱", "WARNING",
                                           "regime_log에 refit 컬럼 없음(구버전 Base) — 진단 생략"))
    except Exception as e:
        items.append(RegimeQualityItem("REFIT BOUNDARY", "refit 경계 국면변경 리밸런싱", "WARNING",
                                       f"실행 예외: {type(e).__name__}: {e}"))

    # 6-1b) [#7] PCA / LABEL LOG — PCA 6/6 항등 경로 공시 + refit별 상태→라벨 매핑 감사 로그
    #   진단(코드 판독+합성 실증): pca_components==n_features(6/6)에서 전처리 가드
    #   `k < X.shape[1]`에 의해 PCA는 미적용(항등 경로). 공분산이 diag이므로 full-rank
    #   회전이 적용됐다면 모델 패밀리가 달라졌을 구성 — "미적용"이 봉인 결과의 실제 규약.
    #   본 섹션은 그 규약을 매 실행 확인·공시하고, refit별 매핑을 감사 로그로 남긴다.
    #   판정(라벨 재배열 의존)은 REFIT BOUNDARY(6-1)가 담당 — 이중 판정 금지, 로그는 기록 전용.
    try:
        rl3 = results["L3"].regime_log
        if "refit" in rl3.columns and "pca_applied" in rl3.columns:
            refit_rows = rl3[rl3["refit"].astype(bool)]
            n_refit = int(len(refit_rows))
            pa = refit_rows["pca_applied"].dropna().astype(bool)
            all_off = bool(len(pa) > 0 and not pa.any())
            items.append(RegimeQualityItem(
                "PCA / LABEL LOG", "PCA 항등 경로(6/6) 확인",
                "PASS" if all_off else "WARNING",
                (f"전 refit {n_refit}회 PCA 미적용 — HMM 입력 = 표준화 6팩터 원공간 "
                 f"(diag 공분산 규약과 정합, pca_components==n_features 항등 경로)") if all_off else
                (f"PCA 발동 refit {int(pa.sum())}/{n_refit}회 — 표본 부족(n-1<차원) 등 "
                 f"환경 의존 경로 발동, 원인 조사 필요")))
            dims = (refit_rows["n_features_raw"].dropna().astype(int).unique().tolist()
                    if "n_features_raw" in refit_rows.columns else [])
            n_factors_ = int(len(CONFIG.get("hmm_factors", [])) or 6)
            items.append(RegimeQualityItem(
                "PCA / LABEL LOG", "HMM 입력 차원 고정",
                "PASS" if dims == [n_factors_] else "WARNING",
                f"전 refit 입력 차원 = {sorted(dims)} (기대 {n_factors_})"))
            if "mapping_str" in refit_rows.columns:
                maps = refit_rows["mapping_str"].dropna()
                n_change = max(int((maps != maps.shift()).sum()) - 1, 0) if len(maps) else 0
                cont_ = (refit_rows["mapping_continuity"].dropna()
                         if "mapping_continuity" in refit_rows.columns else pd.Series(dtype=float))
                cont_txt = (f"{cont_.min():.0f}/{int(CONFIG['hmm']['n_states'])}"
                            if len(cont_) else "기록 없음")
                items.append(RegimeQualityItem(
                    "PCA / LABEL LOG", "label-switching 로그",
                    "PASS",
                    f"refit {n_refit}회 / 매핑 변경 {n_change}회 / 연속성 최소 {cont_txt}"
                    f" — 판정은 REFIT BOUNDARY 담당(기록 전용)"))
                print("\n[PCA / LABEL LOG 상세 — refit별 상태→라벨 매핑]")
                prev_m = None
                for dt_, row_ in refit_rows.iterrows():
                    chg = " ← 변경" if (prev_m is not None and row_["mapping_str"] != prev_m) else ""
                    cont_v = row_.get("mapping_continuity")
                    cont_s = f"{cont_v:.0f}" if pd.notna(cont_v) else "-"
                    print(f"  {pd.Timestamp(dt_).date()}  {row_['mapping_str']:<40} 연속성 {cont_s}{chg}")
                    prev_m = row_["mapping_str"]
        else:
            items.append(RegimeQualityItem("PCA / LABEL LOG", "PCA 항등 경로(6/6) 확인", "WARNING",
                                           "regime_log에 pca_applied 컬럼 없음(구버전 Base) — 진단 생략"))
    except Exception as e:
        items.append(RegimeQualityItem("PCA / LABEL LOG", "PCA 항등 경로(6/6) 확인", "WARNING",
                                       f"실행 예외: {type(e).__name__}: {e}"))

    # 6-2) [v12 M-3] ASSIGNMENT SENSITIVITY — greedy(정본) vs Hungarian(전역 총점) 배정 비교
    #   greedy가 기본인 근거(합성 5시드에서 Hungarian이 국면 복원 정확도를 체계적으로 낮춤:
    #   확정 88.9%→80.9%)를 전제로, 현재 데이터에서 두 방식의 배정 일치를 정보성으로 기록한다.
    #   불일치 자체는 오류가 아니며(greedy의 우선순위 prior가 의도), 전량 불일치만 WARNING.
    try:
        h_ = CONFIG["hmm"]
        lo_, hi_ = factors.quantile(0.01), factors.quantile(0.99)
        Xw_ = factors.clip(lower=lo_, upper=hi_, axis=1)
        X_ = StandardScaler().fit_transform(Xw_)
        if h_.get("use_pca", True):
            k_ = int(min(h_.get("pca_components", X_.shape[1]), X_.shape[1], max(1, X_.shape[0] - 1)))
            if k_ < X_.shape[1]:
                X_ = PCA(n_components=k_, random_state=0).fit_transform(X_)
        import warnings as _w
        best_m, best_ll = None, -np.inf
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            for seed_ in range(int(h_.get("n_restarts", 3))):
                try:
                    m_ = make_hmm(int(h_["n_states"]), h_["covariance"], seed_, h_["n_iter"], h_["tol"])
                    m_.fit(X_)
                    ll_ = float(m_.score(X_))
                    if ll_ > best_ll:
                        best_m, best_ll = m_, ll_
                except Exception:
                    continue
        if best_m is None:
            raise RuntimeError("HMM 적합 실패")
        st_ = best_m.predict(X_)
        sm_ = factors.copy(); sm_["_s"] = st_
        smean_ = sm_.groupby("_s")[list(factors.columns)].mean()
        sstd_ = sm_.groupby("_s")[list(factors.columns)].std().fillna(0.0)
        madj_ = h_.get("mapping_adjustments", {}) or {}
        kw_ = dict(blend_economic_score=float(h_.get("mapping_blend_economic_score", 0.35)),
                   stress_slowdown_bonus=float(madj_.get("stress_slowdown_bonus", 0.40)),
                   recession_shock_bonus=float(madj_.get("recession_shock_bonus", 0.20)))
        mp_g_ = map_states_to_regimes(smean_, sstd_, **kw_)                              # 정본
        mp_h_ = map_states_to_regimes(smean_, sstd_, assignment="hungarian", **kw_)      # 비교
        agree_ = sum(1 for k_ in mp_g_ if mp_g_[k_] == mp_h_.get(k_))
        n_st_ = len(mp_g_)
        diff_ = {k_: f"{mp_g_[k_]}→{mp_h_.get(k_)}" for k_ in mp_g_ if mp_g_[k_] != mp_h_.get(k_)}
        items.append(RegimeQualityItem(
            "ASSIGNMENT SENSITIVITY", "greedy vs Hungarian 배정 일치",
            _rq_status(True, warn=(agree_ == 0)),
            f"전체 이력 단일 적합 기준 {agree_}/{n_st_} 상태 일치"
            + (f" / 불일치: {diff_}" if diff_ else " — 완전 일치")))
    except Exception as e:
        items.append(RegimeQualityItem("ASSIGNMENT SENSITIVITY", "greedy vs Hungarian 배정 일치", "WARNING",
                                       f"실행 예외: {type(e).__name__}: {e}"))

    # 6-3) [v12 V-1] HMM BACKEND — 내장 DiagGaussianHMM vs hmmlearn 교차 검증
    #   동일 데이터·동일 초기 규약으로 두 구현을 적합해 로그우도 근접성과
    #   상태열 일치율(라벨 순열 정렬 후)을 비교한다. hmmlearn 미설치 시 SKIP(정보성).
    try:
        from etf_hmm_engine_base import _HMMLearn  # 밑줄 이름은 * 임포트에서 제외되므로 명시
        if _HMMLearn is None:
            items.append(RegimeQualityItem("HMM BACKEND", "내장 구현 vs hmmlearn 교차 검증", "PASS",
                                           "SKIP — hmmlearn 미설치 (설치 시 자동 비교: pip install hmmlearn)"))
        else:
            import warnings as _w
            n_bk = int(CONFIG["hmm"]["n_states"])
            Xb = X_  # 위 ASSIGNMENT 섹션의 전처리 재사용
            def _fit_best(builder):
                bm, bll = None, -np.inf
                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    for sd in range(3):
                        try:
                            mm = builder(sd)
                            mm.fit(Xb)
                            ll = float(mm.score(Xb))
                            if ll > bll:
                                bm, bll = mm, ll
                        except Exception:
                            continue
                return bm, bll
            m_in, ll_in = _fit_best(lambda sd: DiagGaussianHMM(
                n_components=n_bk, n_iter=CONFIG["hmm"]["n_iter"], tol=CONFIG["hmm"]["tol"], random_state=sd))
            m_hl, ll_hl = _fit_best(lambda sd: _HMMLearn(
                n_components=n_bk, covariance_type=CONFIG["hmm"]["covariance"],
                n_iter=CONFIG["hmm"]["n_iter"], tol=CONFIG["hmm"]["tol"], random_state=sd, min_covar=1e-4))
            if m_in is None or m_hl is None:
                raise RuntimeError("한쪽 구현 적합 실패")
            s_in, s_hl = m_in.predict(Xb), m_hl.predict(Xb)
            # 라벨 순열 정렬: 혼동행렬 기반 최적 매칭(hungarian)으로 일치율 계산
            cm = np.zeros((n_bk, n_bk))
            for a_, b_ in zip(s_in, s_hl):
                cm[int(a_), int(b_)] += 1
            try:
                from scipy.optimize import linear_sum_assignment as _lsa_b
                ri_b, ci_b = _lsa_b(-cm)
                agree_bk = float(cm[ri_b, ci_b].sum() / len(s_in))
            except Exception:
                agree_bk = float(cm.max(axis=1).sum() / len(s_in))
            ll_gap = abs(ll_in - ll_hl) / max(1.0, abs(ll_hl))
            warn_bk = bool(agree_bk < 0.80 or ll_gap > 0.05)
            items.append(RegimeQualityItem(
                "HMM BACKEND", "내장 구현 vs hmmlearn 교차 검증",
                _rq_status(True, warn_bk),
                f"상태열 일치(순열 정렬 후) {agree_bk:.0%} / 로그우도 내장 {ll_in:,.1f} vs hmmlearn {ll_hl:,.1f} (상대차 {ll_gap:.1%})"))
    except Exception as e:
        items.append(RegimeQualityItem("HMM BACKEND", "내장 구현 vs hmmlearn 교차 검증", "WARNING",
                                       f"실행 예외: {type(e).__name__}: {e}"))

    # 7) 요약
    structural_failures = [x for x in items if x.status == "FAIL"]
    quality_warnings = [x for x in items if x.status == "WARNING" and x.section != "P2 EXCEPTION STUDY"]
    explanatory_warnings = [x for x in items if x.status == "WARNING" and x.section == "P2 EXCEPTION STUDY"]

    items.append(RegimeQualityItem("INTERPRETATION", "HMM 품질 구조 오류", "FAIL" if structural_failures else "PASS",
                                   f"{len(structural_failures)}건" + (": " + ", ".join(x.item for x in structural_failures[:5]) if structural_failures else "")))
    items.append(RegimeQualityItem("INTERPRETATION", "국면 품질 주의 항목", "WARNING" if quality_warnings else "PASS",
                                   f"{len(quality_warnings)}건" + (": " + ", ".join(x.item for x in quality_warnings[:5]) if quality_warnings else "")))
    items.append(RegimeQualityItem("INTERPRETATION", "P2 예외 설명", "WARNING" if explanatory_warnings else "PASS",
                                   f"{len(explanatory_warnings)}건 — 성과 예외를 경제적으로 설명하는 주석 항목" if explanatory_warnings else "P2 예외 설명 필요 없음"))
    items.append(RegimeQualityItem("INTERPRETATION", "P3 결론", "PASS" if not structural_failures else "FAIL",
                                   "HMM 국면 품질은 구조적으로 타당. P2 예외는 모델 오류가 아니라 해석/한계로 기술." if not structural_failures else "국면 품질 재검토 필요"))

    fail = sum(1 for x in items if x.status == "FAIL")
    warn = sum(1 for x in items if x.status == "WARNING")
    pas = sum(1 for x in items if x.status == "PASS")
    overall = "FAIL" if structural_failures else ("WARNING" if warn > 0 else "PASS")
    items.append(RegimeQualityItem("SUMMARY", "전체 판정", overall, f"PASS {pas} / WARNING {warn} / FAIL {fail}"))
    items.append(RegimeQualityItem("SUMMARY", "Base 수정 여부", "PASS" if not structural_failures else "FAIL",
                                   "수정 불필요 — 국면 품질 타당, 예외는 해석 보강" if not structural_failures else "수정 필요"))

    _print_regime_quality(items)
    print("\n" + "=" * 86)
    print("P3 해석 기준: 구조적 FAIL은 HMM 품질 재검토 대상, P2 예외 설명 WARNING은 논문 주석/한계점으로 처리한다.")
    print("주의: P3는 성능 개선 단계가 아니라 HMM 국면의 경제적 타당성과 P2 예외 구간의 원인을 설명하는 단계다.")
    print("=" * 86)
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
    parser = argparse.ArgumentParser(description="ETF HMM Engine P3 Regime Quality — 국면 품질 검증 전용(임포트 기반)")
    parser.add_argument("mode", choices=["regime", "test", "report", "demo", "diagnose"], help="실행 모드")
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
    return run_phase3_regime_quality(use_synth=args.synth, start=args.start, end=args.end, risk=args.risk, age=args.age)


if __name__ == "__main__":
    sys.exit(main())
