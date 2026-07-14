# -*- coding: utf-8 -*-
#
# ETF HMM Engine — P1 Audit (데이터/누수/백테스트/벤치마크 감사 전용)
#
# [v11 구조 개선 — 우선순위 1]
#   이 파일은 더 이상 Base 엔진(약 3,300줄)을 복사하지 않는다.
#   etf_hmm_engine_base 를 import 하여 검증 전용 코드만 유지한다.
#   → Base 수정이 즉시 모든 검증에 반영되고, 검증 대상과 실제 엔진의 조용한 불일치가 사라진다.
#
# 사용법:
#   python etf_hmm_p1_audit.py audit            # 실데이터 검증
#   python etf_hmm_p1_audit.py audit --synth    # 합성 데이터 검증 (네트워크 불필요)
#   python etf_hmm_p1_audit.py test              # Base 자체 테스트 위임 실행
#   (report / demo / diagnose 모드는 Base 리포트로 위임)
#
# 운영 원칙: 이 파일은 검증 전용이며 Base 전략/파라미터/성과 로직을 바꾸지 않는다.
#   FAIL은 수정 필요, WARNING은 데이터/해석 한계로 분류해 주석 처리한다.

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
# P1 Audit — Data/Leakage/Backtest/Benchmark 검증 전용
# ============================================================

@dataclass
class AuditItem:
    section: str
    item: str
    status: str
    detail: str = ""


def _audit_status(ok: bool, warn: bool = False) -> str:
    if not ok:
        return "FAIL"
    if warn:
        return "WARNING"
    return "PASS"


def _print_audit(items: list[AuditItem]) -> None:
    order = ["DATA CHECK", "LEAKAGE CHECK", "BACKTEST CHECK", "BENCHMARK CHECK", "P1 DEEP CHECK", "INTERPRETATION", "SUMMARY"]
    for sec in order:
        sec_items = [x for x in items if x.section == sec]
        if not sec_items:
            continue
        print(f"\n[{sec}]")
        width = max(len(x.item) for x in sec_items) if sec_items else 20
        for x in sec_items:
            print(f"{x.item:<{width}} : {x.status:<7} {x.detail}")


def _max_same_tail_run(s: pd.Series) -> int:
    """마지막 값이 뒤에서 몇 개월 연속 반복되는지 계산."""
    s = s.dropna()
    if len(s) == 0:
        return 0
    last = s.iloc[-1]
    n = 0
    for v in reversed(s.tolist()):
        if pd.isna(v) or v != last:
            break
        n += 1
    return n


def _safe_month_label_check(last_idx: pd.Timestamp) -> tuple[str, str]:
    """미래 월말 라벨 여부 점검. 같은 연월의 월말 표기는 WARNING이 아니라 설명 대상으로 처리."""
    today = pd.Timestamp.today().tz_localize(None).normalize()
    last = pd.Timestamp(last_idx).tz_localize(None) if getattr(pd.Timestamp(last_idx), 'tzinfo', None) else pd.Timestamp(last_idx)
    if last <= today:
        return "PASS", f"마지막 인덱스 {last.date()} <= 오늘 {today.date()}"
    if (last.year, last.month) == (today.year, today.month):
        return "PASS", f"마지막 인덱스 {last.date()}는 현재월 월말 라벨로 보임. 오늘 {today.date()}"
    return "FAIL", f"마지막 인덱스 {last.date()}가 현재월 이후 미래월임. 오늘 {today.date()}"


def _audit_cumulative_return(name: str, r: pd.Series) -> tuple[bool, str]:
    r = r.dropna().astype(float)
    if len(r) == 0:
        return False, "수익률 시계열 비어 있음"
    eq = (1.0 + r).cumprod()
    if not np.isfinite(eq).all():
        return False, "누적수익률에 inf/NaN 발생"
    if (eq <= 0).any():
        return False, "누적수익률이 0 이하로 내려감"
    return True, f"{name} 누적수익률 정상 / 최종 {eq.iloc[-1]-1:.1%}"


def _run_light_nan_pattern_check(prices: pd.DataFrame, factors: pd.DataFrame, cash: pd.Series,
                                 profile, cfg: dict) -> tuple[str, str]:
    """[v12 M-2 — P1 편입] NaN 패턴(상장/폐지 정보) 누수 경량 검사.

    값 오염(light look-ahead check)은 잡지 못하는 유형의 누수를 검출한다:
    오염 시점 이후 한 자산의 가격을 NaN으로 만들어(상장폐지 시나리오) '미래의 거래 가능
    여부' 정보가 과거 의사결정에 새고 있으면, 오염 이전 목표비중·국면이 달라진다.
    의사결정 산출물은 오염 시점 행까지(≤ cut) 비교해 정확히 1스텝 누수까지 검출한다.
    """
    try:
        if len(factors) < cfg["hmm"]["min_train_months"] + 36:
            return "WARNING", "표본 부족으로 NaN 패턴 검사 생략"
        cut = factors.index[-6]
        asset = None
        for c in prices.columns:
            col = prices[c]
            if col.loc[col.index >= cut].notna().any() and col.loc[col.index < cut].notna().any():
                asset = c
                break
        if asset is None:
            return "WARNING", "오염 가능한 자산 없음 — NaN 패턴 검사 생략"
        res_a = simulate(factors, prices, cash, profile, cfg, layer="L3")
        p2 = prices.copy()
        p2.loc[p2.index >= cut, asset] = np.nan
        res_b = simulate(factors, p2, cash, profile, cfg, layer="L3")
        common = res_a.perf.index.intersection(res_b.perf.index)
        common = common[common <= cut]
        if len(common) == 0:
            return "WARNING", "비교 가능한 과거 구간 없음"
        same_w = res_a.target_weights.loc[common].equals(res_b.target_weights.loc[common])
        same_r = (res_a.perf.loc[common, "regime"].astype(str).to_numpy()
                  == res_b.perf.loc[common, "regime"].astype(str).to_numpy()).all()
        if same_w and same_r:
            return "PASS", f"{asset} 가격 NaN 오염 후에도 {len(common)}개월 목표비중·국면 불변 (상장정보 누수 없음)"
        return "FAIL", (f"NaN 패턴 오염이 과거 산출물을 변경 — 상장/폐지 정보 look-ahead 의심 "
                        f"(목표비중 동일={same_w}, 국면 동일={bool(same_r)})")
    except Exception as e:
        return "WARNING", f"실행 예외: {type(e).__name__}: {e}"


def _run_light_lookahead_check(prices: pd.DataFrame, factors: pd.DataFrame, cash: pd.Series,
                               profile, cfg: dict) -> tuple[str, str]:
    """미래 구간 팩터를 크게 훼손해도 훼손 이전 구간 L3 결과가 변하지 않는지 확인."""
    try:
        if len(factors) < cfg["hmm"]["min_train_months"] + 36:
            return "WARNING", "표본 부족으로 light look-ahead check 생략"
        cut = factors.index[-6]
        base = simulate(factors, prices, cash, profile, cfg, layer="L3").perf
        pert = factors.copy()
        num_cols = pert.select_dtypes(include=[np.number]).columns
        # 마지막 5개월만 비현실적으로 훼손한다. 이전 결과가 바뀌면 미래 정보 의존 가능성.
        pert.loc[pert.index > cut, num_cols] = pert.loc[pert.index > cut, num_cols] * 100.0 + 999.0
        test = simulate(pert, prices, cash, profile, cfg, layer="L3").perf
        common = base.index.intersection(test.index)
        common = common[common <= cut]
        if len(common) == 0:
            return "WARNING", "비교 가능한 과거 구간 없음"
        same_ret = np.allclose(base.loc[common, "return"].to_numpy(), test.loc[common, "return"].to_numpy(), equal_nan=True)
        same_regime = (base.loc[common, "regime"].astype(str).to_numpy() == test.loc[common, "regime"].astype(str).to_numpy()).all()
        if same_ret and same_regime:
            return "PASS", f"미래 5개월 훼손 후에도 {len(common)}개월 과거 L3 결과 불변"
        return "FAIL", "미래 구간 훼손 후 과거 L3 결과가 변함"
    except Exception as e:
        return "WARNING", f"look-ahead check 실행 중 예외: {type(e).__name__}: {e}"



# ============================================================
# P1 Deep Check — 가격 결측/상장 전 결측/OECD stale 세부 감사
# ============================================================

def _price_nan_profile(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """ETF별 NaN을 상장 전/중간 누락/상장 후 말단 누락으로 분해한다."""
    rows = []
    for col in prices.columns:
        s = prices[col]
        total_nan = int(s.isna().sum())
        first = s.first_valid_index()
        last = s.last_valid_index()
        if first is None or last is None:
            rows.append({
                "ETF": col,
                "first_valid": "없음",
                "last_valid": "없음",
                "total_nan": total_nan,
                "pre_listing_nan": total_nan,
                "internal_nan": 0,
                "post_last_nan": 0,
                "verdict": "FAIL",
                "note": "전체 기간 유효 가격 없음",
            })
            continue
        pre = int(s.loc[:first].isna().sum())
        # loc[:first]는 first 행까지 포함하므로 first_valid 자체는 NaN이 아님. pre는 상장 전 결측 개수로 해석 가능.
        internal = int(s.loc[first:last].isna().sum())
        post = int(s.loc[last:].isna().sum())
        if internal > 0 or post > 0:
            verdict = "FAIL"
            note = "상장 이후 중간/말단 결측 존재"
        elif pre > 0:
            verdict = "PASS"
            note = "상장 전 결측으로 판단"
        else:
            verdict = "PASS"
            note = "결측 없음"
        rows.append({
            "ETF": col,
            "first_valid": str(first.date()),
            "last_valid": str(last.date()),
            "total_nan": total_nan,
            "pre_listing_nan": pre,
            "internal_nan": internal,
            "post_last_nan": post,
            "verdict": verdict,
            "note": note,
        })
    df = pd.DataFrame(rows)
    summary = {
        "total_nan": int(df["total_nan"].sum()) if not df.empty else 0,
        "pre_listing_nan": int(df["pre_listing_nan"].sum()) if not df.empty else 0,
        "internal_nan": int(df["internal_nan"].sum()) if not df.empty else 0,
        "post_last_nan": int(df["post_last_nan"].sum()) if not df.empty else 0,
        "fail_etfs": df.loc[df["verdict"].eq("FAIL"), "ETF"].tolist() if not df.empty else [],
    }
    return df, summary


def _oecd_stale_detail(factors: pd.DataFrame) -> str:
    if "OECD_CLI" not in factors.columns:
        return "OECD_CLI 컬럼 없음"
    s = factors["OECD_CLI"].dropna()
    if s.empty:
        return "OECD_CLI 유효값 없음"
    tail_run = _max_same_tail_run(s)
    last_val = float(s.iloc[-1])
    changed = s[s.ne(s.shift(1))]
    last_change = changed.index[-1] if len(changed) else s.index[0]
    unique_36 = int(s.tail(36).nunique())
    return f"마지막 값 {last_val:.3f} / 최근 동일값 {tail_run}개월 / 마지막 변경 {last_change.date()} / 최근36개월 고유값 {unique_36}개"


def _print_p1_deep_tables(prices: pd.DataFrame, factors: pd.DataFrame, eval_index: pd.Index | None = None) -> list[AuditItem]:
    """P1 Deep Check를 AuditItem으로만 반환한다. 직접 print하지 않아 출력 순서가 깨지지 않는다."""
    items: list[AuditItem] = []
    df, sm = _price_nan_profile(prices)
    status = "FAIL" if sm["internal_nan"] > 0 or sm["post_last_nan"] > 0 or sm["fail_etfs"] else ("WARNING" if sm["total_nan"] > 0 else "PASS")
    detail = (
        f"총 NaN {sm['total_nan']}개 = 상장 전 {sm['pre_listing_nan']}개 + "
        f"상장 후 중간 {sm['internal_nan']}개 + 말단 {sm['post_last_nan']}개"
    )
    if sm["fail_etfs"]:
        detail += f" / 문제 ETF {sm['fail_etfs']}"
    items.append(AuditItem("P1 DEEP CHECK", "가격 NaN 원인 분해", status, detail))

    # ETF별 요약을 한 줄씩 AuditItem으로 남긴다.
    for _, row in df.iterrows():
        st = str(row.get("verdict", "PASS"))
        detail_e = (
            f"first={row.get('first_valid')} / last={row.get('last_valid')} / "
            f"total={int(row.get('total_nan', 0))} / pre={int(row.get('pre_listing_nan', 0))} / "
            f"internal={int(row.get('internal_nan', 0))} / post={int(row.get('post_last_nan', 0))} / {row.get('note')}"
        )
        items.append(AuditItem("P1 DEEP CHECK", f"ETF {row.get('ETF')}", st, detail_e))

    if eval_index is not None and len(eval_index) > 0:
        px_eval = prices.reindex(eval_index)
        df_eval, sm_eval = _price_nan_profile(px_eval)
        status_eval = "FAIL" if sm_eval["internal_nan"] > 0 or sm_eval["post_last_nan"] > 0 or sm_eval["fail_etfs"] else ("WARNING" if sm_eval["total_nan"] > 0 else "PASS")
        detail_eval = (
            f"평가구간 {len(eval_index)}개월 / 총 NaN {sm_eval['total_nan']}개 = 상장 전 {sm_eval['pre_listing_nan']}개 + "
            f"상장 후 중간 {sm_eval['internal_nan']}개 + 말단 {sm_eval['post_last_nan']}개"
        )
        if sm_eval["fail_etfs"]:
            detail_eval += f" / 문제 ETF {sm_eval['fail_etfs']}"
        items.append(AuditItem("P1 DEEP CHECK", "평가구간 가격 NaN", status_eval, detail_eval))
        for _, row in df_eval.iterrows():
            st = str(row.get("verdict", "PASS"))
            detail_e = (
                f"first={row.get('first_valid')} / last={row.get('last_valid')} / "
                f"total={int(row.get('total_nan', 0))} / pre={int(row.get('pre_listing_nan', 0))} / "
                f"internal={int(row.get('internal_nan', 0))} / post={int(row.get('post_last_nan', 0))} / {row.get('note')}"
            )
            items.append(AuditItem("P1 DEEP CHECK", f"평가구간 ETF {row.get('ETF')}", st, detail_e))

    # OECD stale 상세
    run = _max_same_tail_run(factors["OECD_CLI"]) if "OECD_CLI" in factors.columns else 0
    status_o = "WARNING" if run >= 6 else "PASS"
    items.append(AuditItem("P1 DEEP CHECK", "OECD_CLI stale 상세", status_o, _oecd_stale_detail(factors)))

    # 월말 라벨 상세
    if len(factors.index) > 0:
        status_p, detail_p = _safe_month_label_check(factors.index.max())
        items.append(AuditItem("P1 DEEP CHECK", "마지막 월말 라벨 상세", status_p, detail_p))

    # PMI 실제 제외 확인
    pmi_in_factors = "ISM_PMI" in factors.columns
    items.append(AuditItem("P1 DEEP CHECK", "PMI 실제 제외", "PASS" if not pmi_in_factors else "FAIL", f"ISM_PMI in factors = {pmi_in_factors}"))
    return items

def run_p1_audit(use_synth: bool = False, start: str = "1990-01-01", end: str | None = None,
                    risk: str = "보수형", age: str = "30대") -> int:
    """P1 Audit: Base Engine 구조를 유지한 채 계산 신뢰성만 점검."""
    CONFIG["hmm_factors"] = (list(R1_COMBOS[CONFIG["hmm"]["r1_combo"]])
                         if CONFIG.get("hmm", {}).get("r1_combo") else list(SIX_FACTORS))
    profile = _profile_from_args(risk, age)
    items: list[AuditItem] = []

    print("=" * 86)
    print(f"ETF HMM Engine P1 Audit | config hash: {CONFIG['_config_hash']}")
    print("목적: Base Engine 결과 신뢰성 점검 — 데이터/누수/백테스트/BM/누적수익률 감사")
    print("주의: 이 모드는 전략을 바꾸지 않고 PASS/WARNING/FAIL만 출력한다.")
    print("=" * 86)

    try:
        prices, factors, cash, warnings_all, _ = load_base_data(use_synth=use_synth, start=start, end=end)
        items.append(AuditItem("DATA CHECK", "가격 데이터", "PASS", f"{len(prices)}개월 / {prices.index.min().date()} ~ {prices.index.max().date()}"))
        items.append(AuditItem("DATA CHECK", "팩터 데이터", "PASS", f"{factors.shape[1]}개 × {len(factors)}개월 / {factors.index.min().date()} ~ {factors.index.max().date()}"))
    except Exception as e:
        print(f"[FATAL] 데이터 로드 실패: {type(e).__name__}: {e}")
        return 2

    # 1. 데이터 누락 여부
    miss_price = int(prices.isna().sum().sum())
    miss_factor = int(factors.isna().sum().sum())
    _px_nan_df, _px_nan_sm = _price_nan_profile(prices)
    price_nan_ok = (_px_nan_sm["internal_nan"] == 0 and _px_nan_sm["post_last_nan"] == 0 and not _px_nan_sm["fail_etfs"])
    price_nan_detail = (
        f"총 {miss_price}개 / 상장 전 {_px_nan_sm['pre_listing_nan']}개 / "
        f"상장 후 중간 {_px_nan_sm['internal_nan']}개 / 말단 {_px_nan_sm['post_last_nan']}개"
    )
    if _px_nan_sm["fail_etfs"]:
        price_nan_detail += f" / 문제 ETF {_px_nan_sm['fail_etfs']}"
    items.append(AuditItem("DATA CHECK", "가격 결측치", _audit_status(price_nan_ok, warn=(miss_price > 0 and price_nan_ok)), price_nan_detail))
    items.append(AuditItem("DATA CHECK", "팩터 결측치", _audit_status(miss_factor == 0, warn=miss_factor > 0), f"총 {miss_factor}개"))

    # 2. 팩터 규격 일치 여부 — [v15] 등록 규격 = 활성 조합(R1 combo)의 팩터셋, 없으면 6팩터
    try:
        _combo = CONFIG.get("hmm", {}).get("r1_combo")
        expected = list(R1_COMBOS[_combo]) if _combo else list(SIX_FACTORS)
    except Exception:
        expected = list(SIX_FACTORS)
    missing = [c for c in expected if c not in factors.columns]
    extra = [c for c in factors.columns if c not in expected]
    ok_6 = (not missing) and (not extra)
    detail_6 = f"등록 규격 {len(expected)}팩터 / 사용: {', '.join(factors.columns)}"
    if missing:
        detail_6 += f" / 누락: {missing}"
    if extra:
        detail_6 += f" / 규격 외: {extra}"
    items.append(AuditItem("DATA CHECK", "팩터 규격 일치", _audit_status(ok_6), detail_6))

    # Stale check, 특히 OECD_CLI
    for col in factors.columns:
        run = _max_same_tail_run(factors[col])
        status = "WARNING" if run >= 6 else "PASS"
        items.append(AuditItem("DATA CHECK", f"{col} stale", status, f"최근 동일값 연속 {run}개월"))

    # 경고 요약: Base Engine은 PMI를 완전히 제외하므로 ISM_PMI 관련 수집 경고도 없어야 한다.
    pmi_warnings = [w for w in warnings_all if "ISM_PMI" in str(w)]
    other_warnings = [w for w in warnings_all if "ISM_PMI" not in str(w)]
    items.append(AuditItem("DATA CHECK", "PMI 완전 제외", "PASS" if not pmi_warnings and "ISM_PMI" not in factors.columns else "FAIL", f"ISM_PMI 컬럼={('ISM_PMI' in factors.columns)} / PMI 관련 경고 {len(pmi_warnings)}건"))
    items.append(AuditItem("DATA CHECK", "기타 데이터 경고", "WARNING" if other_warnings else "PASS", f"{len(other_warnings)}건"))

    # 3. publication lag 적용 여부
    lag_cfg = CONFIG.get("data", {}).get("publication_lag_months", {})
    needed_lag_keys = ["OECD_CLI", "indpro_level", "core_cpi_index"]
    missing_lag = [k for k in needed_lag_keys if k not in lag_cfg]
    lag_detail = ", ".join(f"{k}={lag_cfg.get(k)}" for k in needed_lag_keys if k in lag_cfg)
    items.append(AuditItem("LEAKAGE CHECK", "publication lag 설정", _audit_status(not missing_lag), lag_detail + (f" / 누락 {missing_lag}" if missing_lag else "")))

    # 4. 미래 데이터 사용 여부 — 월말 라벨 점검 + light look-ahead
    status_p, detail_p = _safe_month_label_check(factors.index.max())
    items.append(AuditItem("LEAKAGE CHECK", "미래 월말 라벨", status_p, detail_p))
    status_l, detail_l = _run_light_lookahead_check(prices, factors, cash, profile, CONFIG)
    items.append(AuditItem("LEAKAGE CHECK", "look-ahead perturbation", status_l, detail_l))
    # [v12 M-2] NaN 패턴(상장/폐지 정보) 누수 검사 — 값 오염이 못 잡는 유형을 별도 검출
    status_n, detail_n = _run_light_nan_pattern_check(prices, factors, cash, profile, CONFIG)
    items.append(AuditItem("LEAKAGE CHECK", "NaN 패턴(상장정보) perturbation", status_n, detail_n))

    # Simulate L1/L2/L3
    results: Dict[str, SimResult] = {}
    for layer in ["L1", "L2", "L3"]:
        try:
            results[layer] = simulate(factors, prices, cash, profile, CONFIG, layer=layer)
            err_n = len(results[layer].errors)
            items.append(AuditItem("BACKTEST CHECK", f"{layer} 실행", "PASS" if err_n == 0 else "WARNING", f"{len(results[layer].perf)}개월 / 에러 {err_n}건"))
        except Exception as e:
            items.append(AuditItem("BACKTEST CHECK", f"{layer} 실행", "FAIL", f"{type(e).__name__}: {e}"))

    if set(results) == {"L1", "L2", "L3"}:
        # 9. 월별 수익률 길이 일치 여부
        idxs = [results[x].perf.index for x in ["L1", "L2", "L3"]]
        same_idx = idxs[0].equals(idxs[1]) and idxs[0].equals(idxs[2])
        items.append(AuditItem("BACKTEST CHECK", "L1/L2/L3 기간 일치", _audit_status(same_idx), f"L1={len(idxs[0])}, L2={len(idxs[1])}, L3={len(idxs[2])}"))

        # 5. 리밸런싱 사유 정상 기록 여부
        valid_reasons = {"초기", "국면변경", "밴드이탈", "정기", "유지", ""}
        for layer in ["L1", "L2", "L3"]:
            pf = results[layer].perf
            if "rebalance" not in pf.columns or "reason" not in pf.columns:
                items.append(AuditItem("BACKTEST CHECK", f"{layer} 리밸런싱 기록", "FAIL", "rebalance/reason 컬럼 없음"))
                continue
            rebal_count = int(pf["rebalance"].sum())
            reason_count = int(pf.loc[pf["rebalance"], "reason"].notna().sum())
            bad_reasons = sorted(set(pf.loc[pf["rebalance"], "reason"].astype(str)) - valid_reasons)
            ok = (reason_count == rebal_count) and not bad_reasons
            items.append(AuditItem("BACKTEST CHECK", f"{layer} 리밸런싱 사유", _audit_status(ok), f"리밸런스 {rebal_count}회 / 사유기록 {reason_count}회" + (f" / 미정의 {bad_reasons}" if bad_reasons else "")))

            # 6. 거래비용 계산 정상 여부
            cost_ok = ("cost" in pf.columns and "turnover" in pf.columns and (pf["cost"].fillna(0) >= -1e-12).all() and (pf["turnover"].fillna(0) >= -1e-12).all())
            approx_rate = (pf["cost"].sum() / pf["turnover"].sum()) if cost_ok and pf["turnover"].sum() > 0 else np.nan
            items.append(AuditItem("BACKTEST CHECK", f"{layer} 거래비용", _audit_status(cost_ok), f"총 turnover {pf.get('turnover', pd.Series(dtype=float)).sum():.2f} / 총 cost {pf.get('cost', pd.Series(dtype=float)).sum():.4f} / 평균비율 {approx_rate:.5f}" if cost_ok else "cost/turnover 컬럼 또는 음수값 문제"))

            # 10. 누적수익률 계산 정상 여부
            ok_c, detail_c = _audit_cumulative_return(layer, pf["return"])
            items.append(AuditItem("BACKTEST CHECK", f"{layer} 누적수익률", _audit_status(ok_c), detail_c))

        # 7. BM 수익률 계산 정상 여부 + 8. Dual Momentum warm-up
        try:
            idx = results["L1"].perf.index
            bench = base_benchmarks(prices, cash, idx, CONFIG)
            bm_cols = ["100% SPY", "60/40", "Equal Weight", "All Weather", "Defensive 40/60", "Dual Momentum"]
            missing_bm = [c for c in bm_cols if c not in bench.columns]
            ok_bm = len(missing_bm) == 0 and bench.index.equals(idx)
            items.append(AuditItem("BENCHMARK CHECK", "BM 컬럼/기간", _audit_status(ok_bm), f"BM={list(bench.columns)} / 기간 {len(bench)}개월" + (f" / 누락 {missing_bm}" if missing_bm else "")))
            for c in bench.columns:
                na = int(bench[c].isna().sum())
                finite = np.isfinite(bench[c].dropna().astype(float)).all()
                items.append(AuditItem("BENCHMARK CHECK", f"BM {c}", _audit_status(na == 0 and finite, warn=na > 0), f"NaN {na}개 / 평균월수익 {bench[c].mean():.3%}"))
                ok_c, detail_c = _audit_cumulative_return(f"BM {c}", bench[c])
                items.append(AuditItem("BENCHMARK CHECK", f"BM {c} 누적", _audit_status(ok_c), detail_c))
            # Dual Momentum warm-up: 초기 행이 NaN 없이 방어자산 처리됐는지 간접 확인
            dm = bench.get("Dual Momentum")
            if dm is not None:
                first12_na = int(dm.head(12).isna().sum())
                items.append(AuditItem("BENCHMARK CHECK", "Dual Momentum warm-up", _audit_status(first12_na == 0), f"초기 12개월 NaN {first12_na}개"))
        except Exception as e:
            items.append(AuditItem("BENCHMARK CHECK", "BM 계산", "FAIL", f"{type(e).__name__}: {e}"))

    # P1 Deep Check: 가격 NaN 원인, 평가구간 NaN, OECD stale, 월말 라벨, PMI 제외
    eval_index = results["L1"].perf.index if set(results) == {"L1", "L2", "L3"} else None
    try:
        items.extend(_print_p1_deep_tables(prices, factors, eval_index=eval_index))
    except Exception as e:
        items.append(AuditItem("P1 DEEP CHECK", "세부 감사 실행", "FAIL", f"{type(e).__name__}: {e}"))

    # Summary
    structural_failures = [x for x in items if x.status == "FAIL"]
    warning_items = [x for x in items if x.status == "WARNING"]
    explainable_keywords = ("상장 전", "stale", "월말 라벨", "현재월", "기타 데이터 경고", "결측", "표본 부족")
    explainable_warnings = [x for x in warning_items if any(k in (x.item + " " + x.detail) for k in explainable_keywords)]
    review_warnings = [x for x in warning_items if x not in explainable_warnings]

    items.append(AuditItem("INTERPRETATION", "Base 수정 필요 오류", "FAIL" if structural_failures else "PASS",
                           f"구조적 FAIL {len(structural_failures)}건" + (" / " + "; ".join(x.item for x in structural_failures[:5]) if structural_failures else "")))
    items.append(AuditItem("INTERPRETATION", "설명 가능한 데이터 한계", "WARNING" if explainable_warnings else "PASS",
                           f"{len(explainable_warnings)}건" + (": " + ", ".join(x.item for x in explainable_warnings[:6]) if explainable_warnings else "")))
    items.append(AuditItem("INTERPRETATION", "추가 검토 필요 WARNING", "WARNING" if review_warnings else "PASS",
                           f"{len(review_warnings)}건" + (": " + ", ".join(x.item for x in review_warnings[:6]) if review_warnings else "")))
    items.append(AuditItem("INTERPRETATION", "P1 결론", "PASS" if not structural_failures else "FAIL",
                           "Base 계산 구조 수정 불필요" if not structural_failures else "Base 구조 수정 후 P1 재실행 필요"))

    counts = {s: sum(1 for x in items if x.status == s) for s in ["PASS", "WARNING", "FAIL"]}
    overall = "FAIL" if structural_failures else ("WARNING" if counts["WARNING"] else "PASS")
    items.append(AuditItem("SUMMARY", "전체 판정", overall, f"PASS {counts['PASS']} / WARNING {counts['WARNING']} / FAIL {counts['FAIL']}"))
    items.append(AuditItem("SUMMARY", "Base 수정 여부", "PASS" if not structural_failures else "FAIL",
                           "수정 불필요 — WARNING은 리포트 주석으로 관리" if not structural_failures else "수정 필요"))

    _print_audit(items)
    print("\n" + "=" * 86)
    print("Audit 해석 기준: FAIL은 수정 필요, WARNING은 데이터/해석 한계로 분류해 주석 처리, PASS는 구조상 이상 없음.")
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
    parser = argparse.ArgumentParser(description="ETF HMM Engine P1 Audit — Base Engine 검증 전용(임포트 기반)")
    parser.add_argument("mode", choices=["audit", "test", "report", "demo", "diagnose"], help="실행 모드")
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
    return run_p1_audit(use_synth=args.synth, start=args.start, end=args.end, risk=args.risk, age=args.age)


if __name__ == "__main__":
    sys.exit(main())
