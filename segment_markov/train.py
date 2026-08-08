#!/usr/bin/env python3
"""
セグメント分解 ＋ マルコフ連鎖 — 学習スクリプト

train_data_prep/ の前処理済みデータからモデルを学習し、
model_params/params.npz に保存する。

使い方:
    python segment_markov/train.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from segment_markov.model import SegmentMarkovModel
from segment_markov.segment import (
    classify_segments, SEGMENT_TYPES, TYPE_INDEX,
)

PREP_DIR   = ROOT / "train_data_prep"
PARAMS_DIR = Path(__file__).resolve().parent / "model_params"


def load_circuits() -> list[pd.DataFrame]:
    """train_data_prep/ の全サーキットを読み込む（鏡像反転込み）。"""
    files = sorted(PREP_DIR.glob("#*.csv"))
    if not files:
        raise FileNotFoundError(f"前処理済みデータが見つかりません: {PREP_DIR}")

    circuits = []
    for f in files:
        df = pd.read_csv(f, sep="\t")
        circuits.append(df)
        # 鏡像反転（曲率の符号を反転 = 左右反転）
        df_mirror = df.copy()
        df_mirror["curvature"] = -df_mirror["curvature"]
        df_mirror["x"] = -df_mirror["x"]
        circuits.append(df_mirror)

    print(f"読み込み完了: {len(files)} サーキット × 2（反転）= {len(circuits)} サンプル")
    return circuits


def print_stats(circuits: list[pd.DataFrame]) -> None:
    """セグメント統計を表示する。"""
    from collections import Counter
    type_counts: Counter = Counter()
    total_segs = 0

    for df in circuits[:len(circuits) // 2]:   # 反転なしの40件のみ集計
        kappa = df["curvature"].values.astype(float)
        segs = classify_segments(kappa)
        for s in segs:
            type_counts[s.seg_type] += 1
            total_segs += 1

    print(f"\nセグメント統計（元の {len(circuits) // 2} サーキット）:")
    print(f"  総セグメント数: {total_segs}")
    for t in SEGMENT_TYPES:
        cnt = type_counts[t]
        pct = 100.0 * cnt / total_segs if total_segs > 0 else 0.0
        print(f"  {t:10s}: {cnt:4d} ({pct:.1f}%)")


def print_transition_matrix(model: SegmentMarkovModel) -> None:
    """遷移確率行列を表示する。"""
    print("\n遷移確率行列 T[from→to] (%):")
    header = "          " + "".join(f"{t:>10s}" for t in SEGMENT_TYPES)
    print(header)
    for i, from_t in enumerate(SEGMENT_TYPES):
        row = f"  {from_t:8s}" + "".join(
            f"  {model.trans_[i, j] * 100:6.1f}%"
            for j in range(len(SEGMENT_TYPES))
        )
        print(row)


def main() -> None:
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== セグメント分解 ＋ マルコフ連鎖 — 学習 ===\n")

    circuits = load_circuits()
    print_stats(circuits)

    model = SegmentMarkovModel()
    model.fit(circuits)
    print_transition_matrix(model)

    save_path = PARAMS_DIR / "params.npz"
    model.save(save_path)
    print(f"\nモデルを保存: {save_path}")


if __name__ == "__main__":
    main()
