#!/usr/bin/env python3
"""
曲率プロファイルモデル — 統計モデル（学習・サンプリング）

40サーキット分の曲率プロファイルを共通長にリサンプリングし、
PCA + 多変量ガウス分布で統計モデルを学習する。
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from scipy.interpolate import interp1d


class CurvatureProfileModel:
    """PCA + 多変量ガウス分布による曲率プロファイルの学習・サンプリング。"""

    def __init__(self, n_components: int = 20, resample_length: int = 5000):
        self.n_components = n_components
        self.resample_length = resample_length
        # fit() 後に設定されるパラメータ
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None   # (k, M)
        self.coef_mean_: np.ndarray | None = None    # (k,)
        self.coef_cov_: np.ndarray | None = None     # (k, k)
        self.lengths_: np.ndarray | None = None      # 訓練サーキットの点数（≈全長 m）

    # ------------------------------------------------------------------
    # 内部ユーティリティ
    # ------------------------------------------------------------------
    @staticmethod
    def _resample(kappa: np.ndarray, target: int) -> np.ndarray:
        """kappa を target 点に等間隔リサンプリング（線形補間）。"""
        n = len(kappa)
        if n == target:
            return kappa.copy()
        old_s = np.linspace(0.0, 1.0, n)
        new_s = np.linspace(0.0, 1.0, target)
        return interp1d(old_s, kappa, kind="linear")(new_s)

    # ------------------------------------------------------------------
    # 学習
    # ------------------------------------------------------------------
    def fit(self, curvature_list: list[np.ndarray]) -> "CurvatureProfileModel":
        """
        Parameters
        ----------
        curvature_list : 40サーキット分の曲率配列リスト（各要素の長さは不揃い）
        """
        M = self.resample_length
        n = len(curvature_list)

        self.lengths_ = np.array([float(len(k)) for k in curvature_list])

        # 全プロファイルを M 点に統一
        X = np.vstack([self._resample(k, M) for k in curvature_list])  # (n, M)

        # PCA（SVD 経由）
        self.mean_ = X.mean(axis=0)
        X_c = X - self.mean_
        _, _, Vt = np.linalg.svd(X_c, full_matrices=False)
        k = min(self.n_components, n - 1)
        self.components_ = Vt[:k]  # (k, M)

        # PCA 係数に多変量ガウスをフィット
        coefs = X_c @ self.components_.T  # (n, k)
        self.coef_mean_ = coefs.mean(axis=0)
        cov = np.cov(coefs.T)
        if cov.ndim == 0:
            cov = cov.reshape(1, 1)
        # 数値安定化のため小さな正則化項を加える
        self.coef_cov_ = cov + 1e-6 * np.eye(k)

        return self

    # ------------------------------------------------------------------
    # サンプリング
    # ------------------------------------------------------------------
    def sample(
        self,
        rng: np.random.Generator | None = None,
        target_length_m: int | None = None,
        n_effective_components: int | None = None,
        variance_scale: float = 1.0,
    ) -> tuple[np.ndarray, int]:
        """
        新しい曲率プロファイルをサンプリングする。

        Parameters
        ----------
        n_effective_components : 使用する主成分数（None で全成分を使用）。
            小さくするほど平滑な（コーナー数が適切な）プロファイルになる。
        variance_scale : PCA 係数の分散スケール係数（0〜1）。
            1.0 = 訓練データの分散そのまま、0.3 = 縮小して平均近傍をサンプリング。

        Returns
        -------
        kappa : 曲率プロファイル（target_length_m 点）
        target_length_m : 実際の目標長（m）
        """
        if rng is None:
            rng = np.random.default_rng()

        # 目標長を決定（訓練データ分布から 3500〜7000 m の範囲でサンプリング）
        if target_length_m is None:
            mu = float(self.lengths_.mean())
            sigma = float(self.lengths_.std())
            L = int(np.clip(rng.normal(mu, sigma), 3500, 7000))
            target_length_m = L

        # 有効主成分数を決定
        k_total = len(self.coef_mean_)
        k = k_total if n_effective_components is None else min(n_effective_components, k_total)

        # PCA 係数をサンプリング（分散スケーリングあり）
        coefs_k = rng.multivariate_normal(
            self.coef_mean_[:k],
            self.coef_cov_[:k, :k] * variance_scale,
        )
        # 使用しない高次成分は 0 にする
        coefs = np.zeros(k_total)
        coefs[:k] = coefs_k

        # 逆変換で M 点の曲率プロファイルを復元
        kappa_M = self.mean_ + coefs @ self.components_

        # 目標長にリサンプリング
        kappa = self._resample(kappa_M, target_length_m)
        return kappa, target_length_m

    # ------------------------------------------------------------------
    # 保存・読み込み
    # ------------------------------------------------------------------
    def save(self, filepath: str | Path) -> None:
        np.savez(
            filepath,
            mean=self.mean_,
            components=self.components_,
            coef_mean=self.coef_mean_,
            coef_cov=self.coef_cov_,
            lengths=self.lengths_,
            n_components=np.array([self.n_components]),
            resample_length=np.array([self.resample_length]),
        )

    @classmethod
    def load(cls, filepath: str | Path) -> "CurvatureProfileModel":
        data = np.load(filepath)
        obj = cls(
            n_components=int(data["n_components"][0]),
            resample_length=int(data["resample_length"][0]),
        )
        obj.mean_ = data["mean"]
        obj.components_ = data["components"]
        obj.coef_mean_ = data["coef_mean"]
        obj.coef_cov_ = data["coef_cov"]
        obj.lengths_ = data["lengths"]
        return obj
