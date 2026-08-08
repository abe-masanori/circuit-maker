#!/usr/bin/env python3
"""
曲率プロファイルモデル — 学習スクリプト

train_data_prep/ の曲率プロファイルから PCA + 多変量ガウスモデルを学習し、
model_params/params.npz に保存する。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from curvature_profile.model import CurvatureProfileModel

PREP_DIR   = ROOT / "train_data_prep"
PARAMS_DIR = Path(__file__).resolve().parent / "model_params"

N_COMPONENTS   = 20
RESAMPLE_LENGTH = 5000


def load_curvature_profiles() -> list[np.ndarray]:
    """train_data_prep/ から全サーキットの曲率プロファイルを読み込む。"""
    files = sorted(PREP_DIR.glob("#*.csv"))
    if not files:
        raise FileNotFoundError(f"前処理済みデータが見つかりません: {PREP_DIR}")

    profiles = []
    for f in files:
        df = pd.read_csv(f, sep="\t")
        kappa = df["curvature"].values.astype(float)
        profiles.append(kappa)
        profiles.append(-kappa)   # 左右反転（曲率符号を反転 = 鏡像）

    lengths = [len(p) for p in profiles]
    n_orig = len(profiles) // 2
    print(f"読み込み完了: {n_orig} サーキット + 反転 {n_orig} = 計 {len(profiles)} サンプル")
    print(f"  長さ: 最小={min(lengths):,}点, 最大={max(lengths):,}点, 平均={np.mean(lengths):.0f}点")
    return profiles


def print_pca_stats(model: CurvatureProfileModel, profiles: list[np.ndarray]) -> None:
    """PCA の寄与率を表示する。"""
    from scipy.interpolate import interp1d

    M = model.resample_length
    X = np.vstack([
        interp1d(np.linspace(0, 1, len(k)), k, kind="linear")(np.linspace(0, 1, M))
        for k in profiles
    ])
    X_c = X - model.mean_
    _, S, _ = np.linalg.svd(X_c, full_matrices=False)
    explained = (S ** 2) / np.sum(S ** 2)
    k = len(model.coef_mean_)
    print(f"\nPCA 主成分数: {k}")
    for i in [4, 9, 14, k - 1]:
        if i < len(explained):
            print(f"  上位 {i+1:2d} 成分の累積寄与率: {100 * explained[:i+1].sum():.1f}%")


def main() -> None:
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 曲率プロファイルモデル — 学習 ===\n")

    profiles = load_curvature_profiles()

    model = CurvatureProfileModel(
        n_components=N_COMPONENTS,
        resample_length=RESAMPLE_LENGTH,
    )
    model.fit(profiles)
    print_pca_stats(model, profiles)

    save_path = PARAMS_DIR / "params.npz"
    model.save(save_path)
    print(f"\nモデルを保存: {save_path}")


if __name__ == "__main__":
    main()
