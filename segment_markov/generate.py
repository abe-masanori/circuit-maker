#!/usr/bin/env python3
"""
セグメント分解 ＋ マルコフ連鎖 — 生成スクリプト

学習済みモデルからサーキットを生成し outputs/ に保存する。
バリデーション結果は index.tsv に出力される。

使い方:
    python segment_markov/generate.py [--n N] [--seed SEED]
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from segment_markov.model import SegmentMarkovModel
from segment_markov.segment import (
    segments_to_path,
    compute_curvature,
)
from validate.validate import build_index

PARAMS_PATH = Path(__file__).resolve().parent / "model_params" / "params.npz"
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"

# 解析的閉ループが失敗した場合の外側リトライ上限
MAX_OUTER_RETRIES = 20


def _center(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x - x.mean(), z - z.mean()


def save_circuit(
    filepath: Path,
    x: np.ndarray,
    z: np.ndarray,
    curvature: np.ndarray,
) -> None:
    pd.DataFrame({"x": x, "z": z, "curvature": curvature}).to_csv(
        filepath, sep="\t", index=False, float_format="%.6f"
    )


def generate_one(
    model: SegmentMarkovModel,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """
    1サーキット生成を試みる（解析的閉ループ方式）。

    Returns
    -------
    (x, z, curvature, closure_error) or None（生成失敗）
    """
    for _ in range(MAX_OUTER_RETRIES):
        direction = int(rng.choice([-1, 1]))
        segs = model.generate_segments(rng=rng, direction=direction)

        if segs is None:
            continue

        x, z = segments_to_path(segs)
        closure = float(np.sqrt((x[-1] - x[0]) ** 2 + (z[-1] - z[0]) ** 2))

        x, z = _center(x, z)
        curvature = compute_curvature(x, z)
        return x, z, curvature, closure

    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="セグメント分解 ＋ マルコフ連鎖でサーキットを生成する"
    )
    parser.add_argument("--n",    type=int, default=10,   help="生成数（デフォルト: 10）")
    parser.add_argument("--seed", type=int, default=None, help="乱数シード")
    args = parser.parse_args()

    if not PARAMS_PATH.exists():
        print(f"エラー: 学習済みモデルが見つかりません: {PARAMS_PATH}")
        print("先に train.py を実行してください。")
        sys.exit(1)

    model = SegmentMarkovModel.load(PARAMS_PATH)
    rng   = np.random.default_rng(args.seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = OUTPUTS_DIR / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=== セグメント分解 ＋ マルコフ連鎖 — 生成 ===\n")
    print(f"生成数           : {args.n}")
    print(f"シード           : {args.seed}")
    print(f"出力先           : {run_dir}\n")

    for i in range(1, args.n + 1):
        result = generate_one(model, rng)

        if result is None:
            print(f"  [{i:03d}] スキップ（解析的閉ループ失敗）")
            continue

        x, z, curvature, closure = result
        filepath = run_dir / f"generated_{i:03d}.tsv"
        save_circuit(filepath, x, z, curvature)
        print(
            f"  [{i:03d}] N={len(x):,}点  "
            f"closure={closure:.2f}m  "
            f"-> {filepath.name}"
        )

    n_generated = len(list(run_dir.glob("generated_*.tsv")))
    print(f"\n生成完了: {n_generated} / {args.n} 件")

    print(f"\n--- バリデーション ({n_generated} 件) ---")
    build_index(run_dir)


if __name__ == "__main__":
    main()
