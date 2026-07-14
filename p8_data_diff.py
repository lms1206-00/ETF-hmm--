# -*- coding: utf-8 -*-
# [D2 진단] 같은 프로세스에서 데이터를 2회 인출해 어느 셀이 흔들리는지 특정한다.
# 사용법: python p8_data_diff.py
import sys
import pandas as pd
from etf_hmm_engine_base import load_base_data, data_hash

p1, f1, c1, _, _ = load_base_data(use_synth=False)
p2, f2, c2, _, _ = load_base_data(use_synth=False)
print("\n[지문] 1차:", data_hash(f1, p1), "/ 2차:", data_hash(f2, p2), "(완결월 기준 — 동일이어야 정상)")
for name, a, b in [("prices", p1, p2), ("factors", f1, f2)]:
    common_idx = a.index.intersection(b.index)
    common_col = a.columns.intersection(b.columns)
    da, db = a.loc[common_idx, common_col], b.loc[common_idx, common_col]
    neq = (da != db) & ~(da.isna() & db.isna())
    n = int(neq.values.sum())
    print(f"[{name}] 상이 셀 {n}개" + ("" if n == 0 else " — 위치:"))
    if n:
        for col in common_col:
            rows = neq.index[neq[col]]
            for dt in rows[:3]:
                print(f"    {col} @ {dt.date()}: {da.loc[dt,col]!r} → {db.loc[dt,col]!r}")
    if len(a.index) != len(b.index):
        print(f"    (행 수 상이: {len(a.index)} vs {len(b.index)})")
print("\n해석: 상이 셀이 마지막(진행 중) 월에만 있으면 미완성 바 틱 — 완결월 지문으로 해결됨.")
print("완결월 범위에서 상이가 나오면 소스 비결정성 — 해당 시리즈의 인출 경로 조사 필요.")
