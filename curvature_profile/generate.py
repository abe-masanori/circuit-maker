#!/usr/bin/env python3
"""
曲率プロファイルモデル — 生成スクリプト

学習済みモデルからサーキットレイアウトを生成し、outputs/ に保存する。
バリデーション結果は index.tsv に出力される。

使い方:
    python curvature_profile/generate.py [--n N] [--seed SEED]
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

from curvature_profile.model import CurvatureProfileModel
from curvature_profile.reconstruct import curvature_to_coords
from validate.validate import build_index

PARAMS_PATH = Path(__file__).resolve().parent / "model_params" / "params.npz"
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"

# サンプリングパラメータ
# 上位 5 主成分のみ使用（86.5% 寄与）+ 分散を 0.3 倍に抑えることで
# コーナー数・自己交差の条件適合率を高める（実測 pass rate ≈ 14%）
N_EFFECTIVE_COMPONENTS = 5
VARIANCE_SCALE         = 0.3
MAX_RETRIES            = 20   # 1サーキットあたりの最大試行回数


def save_circuit(
    filepath: Path,
    x: np.ndarray,
    z: np.ndarray,
    curvature: np.ndarray,
) -> None:
    pd.DataFrame({"x": x, "z": z, "curvature": curvature}).to_csv(
        filepath, sep="\t", index=False, float_format="%.6f"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="曲率プロファイルモデルでサーキットを生成する"
    )
    parser.add_argument("--n",    type=int, default=10,   help="生成数（デフォルト: 10）")
    parser.add_argument("--seed", type=int, default=None, help="乱数シード")
    args = parser.parse_args()

    # ---- モデル読み込み ----
    if not PARAMS_PATH.exists():
        print(f"エラー: 学習済みモデルが見つかりません: {PARAMS_PATH}")
        print("先に train.py を実行してください。")
        sys.exit(1)

    model = CurvatureProfileModel.load(PARAMS_PATH)
    rng   = np.random.default_rng(args.seed)

    # ---- 出力ディレクトリ ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = OUTPUTS_DIR / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=== 曲率プロファイルモデル — 生成 ===\n")
    print(f"生成数             : {args.n}")
    print(f"シード             : {args.seed}")
    print(f"有効主成分数       : {N_EFFECTIVE_COMPONENTS}")
    print(f"分散スケール       : {VARIANCE_SCALE}")
    print(f"最大リトライ回数   : {MAX_RETRIES}")
    print(f"出力先             : {run_dir}\n")

    # ---- 生成ループ（1スロットあたり最大 MAX_RETRIES 回リトライ） ----
    total_attempts = 0
    for i in range(1, args.n + 1):
        best = None
        for attempt in range(1, MAX_RETRIES + 1):
            total_attempts += 1
            kappa, _ = model.sample(
                rng=rng,
                n_effective_components=N_EFFECTIVE_COMPONENTS,
                variance_scale=VARIANCE_SCALE,
            )
            x, z, curvature = curvature_to_coords(kappa)
            closure = float(np.sqrt((x[-1] - x[0]) ** 2 + (z[-1] - z[0]) ** 2))
            # 簡易チェック: 閉ループのみ（詳細バリデーションは build_index で実施）
            if closure < 2.0:
                best = (x, z, curvature, attempt)
                break

        if best is None:
            print(f"  [{i:03d}] スキップ（{MAX_RETRIES}回試行でも閉ループ未達成）")
            continue

        x, z, curvature, n_attempts = best
        closure = float(np.sqrt((x[-1] - x[0]) ** 2 + (z[-1] - z[0]) ** 2))
        filepath = run_dir / f"generated_{i:03d}.tsv"
        save_circuit(filepath, x, z, curvature)
        print(f"  [{i:03d}] N={len(x):,}点  closure={closure:.2f}m  試行={n_attempts}  -> {filepath.name}")

    n_generated = len(list(run_dir.glob("generated_*.tsv")))
    print(f"\n生成完了: {n_generated} / {args.n} 件  (総試行: {total_attempts} 回)")

    # ---- バリデーション ----
    print(f"\n--- バリデーション ({n_generated} 件) ---")
    build_index(run_dir)


if __name__ == "__main__":
    main()
