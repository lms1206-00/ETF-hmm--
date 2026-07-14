# -*- coding: utf-8 -*-
#
# ETF HMM Engine — P5 KRW 환산·세후 검증 (#14, 사전 등록 §16)
#
# 원칙: 엔진·CONFIG·테이블 무변경 — 보고 오버레이 전용. FX·세금은 국면 판정·배분에
#       불개입하므로 지문(config/tables hash) 불변, 재봉인 불요.
#
# 사용법:
#   python etf_hmm_p5_krw_tax.py krwtax            # 실데이터
#   python etf_hmm_p5_krw_tax.py krwtax --synth    # 합성 (FX도 합성 — 동작 검증용)
#
# 판정 (§16.4, 결과 확인 전 고정):
#   K1 환산 무결성   : FX 월말 결측 0 → FAIL 게이트
#   K2 세후 계층 유지 : 세후 Sharpe L3 > L2 > L1−0.05 (3프로필) → 미달 WARNING
#   K3 최보수 비교   : L3 세후(KRW) ≥ 60/40 무과세(KRW) (3프로필) → 미달 WARNING
#   K4 환노출 공시   : KRW vs USD Vol·MDD 변화폭 (판정 아님)
#
# 세후 근사 (§16.3): 22%, 연내 통산, 이월공제 불가, 기본공제 무시(보수), 기말 청산 없음.
#   실현비율_y = min(1, 연간 one-way 턴오버_y ÷ 연평균 비현금 비중_y)
#   세금_y = 22% × max(0, 연간 손익_y × 실현비율_y)  → 연말 월에 차감.

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional

from etf_hmm_engine_base import *  # noqa: F401,F403
from etf_hmm_engine_base import _profile_from_args, _fred_csv_fallback  # noqa: F401

TAX_RATE = 0.22
REP_PROFILES = [("공격형", "20대"), ("중립형", "40대"), ("보수형", "60대")]
NONCASH = ["SPY", "QQQ", "IWM", "VWO", "TLT", "SHY", "GLD", "VNQ", "SOXX"]


@dataclass
class P5Item:
    section: str
    item: str
    status: str
    detail: str = ""


def _print_items(items: List[P5Item]) -> None:
    order = ["FX CHECK", "KRW PERFORMANCE", "AFTER-TAX CHECK", "FX EXPOSURE", "SUMMARY"]
    width = max(len(i.item) for i in items) + 2
    for sec in order:
        rows = [i for i in items if i.section == sec]
        if not rows:
            continue
        print(f"\n[{sec}]")
        for i in rows:
            print(f"{i.item:<{width}}: {i.status:<7} {i.detail}")


def _fetch_usdkrw(start: str, end: Optional[str], use_synth: bool,
                  idx: pd.DatetimeIndex) -> tuple[pd.Series, str]:
    """USD/KRW 월말 환율. 1순위 FRED DEXKOUS(CSV), 2순위 yfinance KRW=X, 합성 모드는 랜덤워크."""
    if use_synth:
        rng = np.random.default_rng(42)
        fx = pd.Series(1200.0 * np.exp(np.cumsum(rng.normal(0.0, 0.025, len(idx)))), index=idx)
        return fx, "synthetic(랜덤워크 σ2.5%/월)"
    try:
        df = _fred_csv_fallback("DEXKOUS", start, end)
        s = df.iloc[:, 0] if isinstance(df, pd.DataFrame) else df
        fx = s.astype(float).resample("ME").last().ffill()
        return fx, "FRED DEXKOUS (월말)"
    except Exception as e1:
        try:
            import yfinance as yf
            h = yf.download("KRW=X", start=start, end=end, interval="1mo",
                            auto_adjust=True, progress=False)["Close"]
            fx = (h.iloc[:, 0] if isinstance(h, pd.DataFrame) else h).astype(float)
            fx.index = fx.index + pd.offsets.MonthEnd(0)
            return fx.resample("ME").last().ffill(), "yfinance KRW=X (폴백)"
        except Exception as e2:
            raise RuntimeError(f"FX 수집 실패: FRED={_short_error(e1)} / yf={_short_error(e2)}")


def _to_krw(r_usd: pd.Series, fx_ret: pd.Series) -> pd.Series:
    a = r_usd.dropna()
    f = fx_ret.reindex(a.index).fillna(0.0)
    return (1 + a) * (1 + f) - 1


def _annual_tax_series(r_net: pd.Series, turnover: pd.Series,
                       noncash_w: pd.Series) -> pd.Series:
    """§16.3 근사 — 세후 경로 단일 기준(연도 손익·과세·이월이 모두 세후 자산 위에서 정의).

    연말마다: 손익_y = 세후자산(연말, 과세 전) − 세후자산(연초),
    실현비율_y = min(1, Σ턴오버_y ÷ 평균 비현금비중_y), 세금 = 22% × max(0, 손익_y × 실현비율_y)
    를 연말 월 수익률에서 차감. 손실 연도는 과세 0 (연내 통산·이월공제 불가 반영)."""
    # [수리 2026-07-09] 호출자가 r_net을 절단(완결월 트림 등)한 경우를 방어 — 입력 정렬
    turnover = turnover.reindex(r_net.index).fillna(0.0)
    noncash_w = noncash_w.reindex(r_net.index).ffill()
    dates = r_net.index
    out = []
    eq = 1.0            # 세후 자산 경로
    year_start = 1.0    # 당해 연초의 세후 자산
    for i, dt in enumerate(dates):
        r = float(r_net.iloc[i])
        eq *= (1 + r)
        is_year_end = (i == len(dates) - 1) or (dates[i + 1].year != dt.year)
        if is_year_end:
            m = dates.year == dt.year
            gain = eq - year_start
            to_y = float(turnover[m].sum())
            expw = float(noncash_w[m].mean())
            expw = expw / 100.0 if expw > 1.5 else expw   # 비중 0~100 스케일 방어
            frac = min(1.0, to_y / max(expw, 1e-9))
            tax = TAX_RATE * max(0.0, gain * frac)
            if tax > 0:
                new_eq = eq - tax
                r = (1 + r) * (new_eq / eq) - 1
                eq = new_eq
            year_start = eq
        out.append(r)
    return pd.Series(out, index=dates)


def run_p5(use_synth: bool = False, start: str = "1990-01-01",
           end: Optional[str] = None) -> int:
    print("=" * 86)
    print(f"ETF HMM Engine P5 KRW·세후 검증 | config hash: {CONFIG['_config_hash']} "
          f"| tables hash: {CONFIG.get('_tables_hash', tables_hash())}")
    print("목적: 서비스 제공 관점의 KRW 환산 성과와 세후(양도세 22% 근사) 결론 유지 검증")
    print("주의: 보고 오버레이 전용 — 국면 판정·배분·지문에 불개입. 세후는 보수적 근사(§16.3).")
    print("=" * 86)

    prices, factors, cash, warns, _ = load_base_data(use_synth=use_synth, start=start, end=end)
    for w in warns:
        print(f"[경고] {w}")

    items: List[P5Item] = []
    sims: Dict[str, Dict[str, SimResult]] = {}
    for risk, age in REP_PROFILES:
        key = f"{risk}|{age}"
        sims[key] = {}
        for layer in ["L1", "L2", "L3"]:
            sims[key][layer] = simulate(factors, prices, cash, _profile_from_args(risk, age),
                                        CONFIG, layer=layer)
        print(f"[실행] {key}: {len(sims[key]['L3'].perf)}개월")

    idx = sims[f"{REP_PROFILES[0][0]}|{REP_PROFILES[0][1]}"]["L3"].perf.index
    bench = benchmarks(prices, cash, idx, CONFIG)
    rf_usd = align_rf(cash, idx)

    # --- K1: FX ---
    fx, fx_src = _fetch_usdkrw(start, end, use_synth, idx)
    fx = fx.reindex(idx).ffill()
    n_na = int(fx.isna().sum())
    fx_ret = fx.pct_change().fillna(0.0)
    items.append(P5Item("FX CHECK", "K1 환산 무결성",
                        "PASS" if n_na == 0 else "FAIL",
                        f"소스 {fx_src} / 평가 {len(idx)}개월 / 결측 {n_na}개"
                        + (f" / 기간 환율 {fx.iloc[0]:.0f}→{fx.iloc[-1]:.0f}" if n_na == 0 else "")))
    if n_na > 0:
        _print_items(items)
        return 1
    rf_krw = _to_krw(rf_usd, fx_ret)

    # --- KRW 성과 + K2/K3/K4 ---
    rows = []
    k2_viol, k3_viol = [], []
    for risk, age in REP_PROFILES:
        key = f"{risk}|{age}"
        sh_at = {}
        for layer in ["L1", "L2", "L3"]:
            res = sims[key][layer]
            pf = res.perf
            r_usd = pf["return"]
            r_krw = _to_krw(r_usd, fx_ret)
            noncash_w = res.weights[[c for c in NONCASH if c in res.weights.columns]].sum(axis=1)
            r_at_usd = _annual_tax_series(r_usd, pf["turnover"], noncash_w)
            r_at_krw = _to_krw(r_at_usd, fx_ret)
            m_usd = extended_metrics_series(r_usd, rf_usd)
            m_krw = extended_metrics_series(r_krw, rf_krw)
            m_at = extended_metrics_series(r_at_krw, rf_krw)
            sh_at[layer] = float(m_at["Sharpe"])
            rows.append({"프로필": key, "레이어": layer,
                         "USD Sharpe": m_usd["Sharpe"], "KRW Sharpe": m_krw["Sharpe"],
                         "세후KRW Sharpe": m_at["Sharpe"],
                         "USD MDD": m_usd["MDD"], "KRW MDD": m_krw["MDD"],
                         "세후KRW CAGR": m_at["CAGR"], "USD Vol": m_usd["Volatility"],
                         "KRW Vol": m_krw["Volatility"]})
        if not (sh_at["L3"] > sh_at["L2"] - 1e-9 and sh_at["L2"] > sh_at["L1"] - 0.05 - 1e-9):
            k2_viol.append(f"{key}(L1/L2/L3={sh_at['L1']:.2f}/{sh_at['L2']:.2f}/{sh_at['L3']:.2f})")
        # K3: L3 세후(KRW) vs 60/40 무과세(KRW)
        b_krw = _to_krw(bench["60/40"], fx_ret)
        sh_b = float(extended_metrics_series(b_krw, rf_krw)["Sharpe"])
        if sh_at["L3"] < sh_b - 1e-9:
            k3_viol.append(f"{key}(L3세후 {sh_at['L3']:.2f} < 60/40무세 {sh_b:.2f})")

    tbl = pd.DataFrame(rows)
    print("\n" + "-" * 86)
    print("KRW 환산·세후 성과 (세후 = 양도세 22% 턴오버 근사, §16.3 — 보수적)")
    disp = tbl.copy()
    for c in ["USD Sharpe", "KRW Sharpe", "세후KRW Sharpe"]:
        disp[c] = disp[c].map(lambda x: f"{x:.2f}")
    for c in ["USD MDD", "KRW MDD", "세후KRW CAGR", "USD Vol", "KRW Vol"]:
        disp[c] = disp[c].map(lambda x: f"{x:.1%}")
    print(disp.to_string(index=False))

    items.append(P5Item("AFTER-TAX CHECK", "K2 세후 계층 유지 (L3>L2>L1−0.05)",
                        "PASS" if not k2_viol else "WARNING",
                        "3프로필 전부 유지" if not k2_viol else f"위반: {'; '.join(k2_viol)}"))
    items.append(P5Item("AFTER-TAX CHECK", "K3 최보수 비교 (L3 세후 ≥ 60/40 무과세)",
                        "PASS" if not k3_viol else "WARNING",
                        "3프로필 전부 우위" if not k3_viol else f"미달: {'; '.join(k3_viol)}"))

    # K4: 환노출 공시 (L3 기준)
    l3 = tbl[tbl["레이어"] == "L3"]
    dvol = (l3["KRW Vol"] - l3["USD Vol"]).mean()
    dmdd = (l3["KRW MDD"].abs() - l3["USD MDD"].abs()).mean()
    fx_vol = float(fx_ret.std() * np.sqrt(12))
    items.append(P5Item("FX EXPOSURE", "K4 환노출 정량 공시 (판정 아님)",
                        "PASS",
                        f"원/달러 연변동성 {fx_vol:.1%} / L3 Vol 변화 평균 {dvol:+.1%} / "
                        f"L3 |MDD| 변화 평균 {dmdd:+.1%} — 환헤지 없음 공시 필수"))

    n_warn = sum(1 for i in items if i.status == "WARNING")
    n_fail = sum(1 for i in items if i.status == "FAIL")
    items.append(P5Item("SUMMARY", "전체 판정",
                        "FAIL" if n_fail else ("WARNING" if n_warn else "PASS"),
                        f"PASS {sum(1 for i in items if i.status=='PASS')} / "
                        f"WARNING {n_warn} / FAIL {n_fail}"))
    _print_items(items)

    log_evaluation("p5_krwtax", start, end,
                   f"K2 {'PASS' if not k2_viol else 'WARN'} / K3 {'PASS' if not k3_viol else 'WARN'}"
                   + (" | synth" if use_synth else ""))
    print("\n" + "=" * 86)
    print("P5 해석 기준: K1 FAIL은 데이터 문제(수정 대상). K2/K3 WARNING은 은폐가 아니라")
    print("서비스 공시 문구에 반영할 사실이다. 세후 수치는 근사이며 개인 과세는 계좌·공제에 따라 다르다.")
    print("=" * 86)
    return 1 if n_fail else 0


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="ETF HMM Engine P5 — KRW 환산·세후 검증 (#14)")
    parser.add_argument("mode", choices=["krwtax"], help="실행 모드")
    parser.add_argument("--start", default="1990-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--synth", action="store_true")
    args = parser.parse_args()
    return run_p5(use_synth=args.synth, start=args.start, end=args.end)


if __name__ == "__main__":
    sys.exit(main())
