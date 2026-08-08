#!/usr/bin/env python3
"""
曲率プロファイルモデル — 曲率 → 2D座標変換・閉ループ調整

フレネ＝セレ公式で曲率列を積分して座標列を生成し、
線形ドリフト補正で閉ループを保証する。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

# 最小コーナー半径 8 m → 最大|曲率| 1/8 m⁻¹
_MAX_KAPPA = 1.0 / 8.0

# 高周波ノイズ除去用ガウス平滑化の標準偏差（m）
# 実コーナーの幅（~50m）は保持しつつ、スプライン係数混合由来の
# 短周期振動（< 20m）を除去する
_SMOOTH_SIGMA = 20.0

# ヘアピン注入パラメータ
_HAIRPIN_KAPPA  = 1.0 / 18.0   # 目標曲率（R=18m）：ヘアピン判定 R≤25m を余裕をもって満たす
_HAIRPIN_SIGMA  = 15.0          # ガウスバンプの幅（m）：注入幅≈45m


def _ensure_hairpin(kappa: np.ndarray, sign: int, ds: float) -> np.ndarray:
    """
    ヘアピン（|κ| ≥ 1/25）が存在しない場合、平坦区間にガウスバンプを追加する。

    処理:
      1. 最も曲率が小さい区間（ストレート）の中央位置を探す
      2. 高さ _HAIRPIN_KAPPA・幅 _HAIRPIN_SIGMA のガウスバンプを加算
      3. ∑κ·ds = ±2π を再スケーリングで維持
    """
    _HAIRPIN_THRESH = 1.0 / 25.0

    # ヘアピンがすでに存在すれば何もしない
    if float(np.max(np.abs(kappa))) >= _HAIRPIN_THRESH:
        return kappa

    N = len(kappa)
    s = np.arange(N, dtype=float)

    # 最も平坦な位置を探す（ストレートの中央 → ヘアピン設置に最適）
    smooth_abs = gaussian_filter1d(np.abs(kappa), sigma=100.0, mode="wrap")
    s0 = int(np.argmin(smooth_abs))

    # 周期距離でガウスバンプを生成
    d = np.abs(s - s0)
    d = np.minimum(d, N - d)
    bump = _HAIRPIN_KAPPA * np.exp(-0.5 * (d / _HAIRPIN_SIGMA) ** 2)

    kappa_new = kappa + sign * bump

    # |κ| ≤ 1/8 のクリップは注入後も維持（ヘアピン幅が狭いため通常は超えない）
    kappa_new = np.clip(kappa_new, -_MAX_KAPPA, _MAX_KAPPA)

    # ∑κ·ds = ±2π を再スケーリング
    total = float(np.sum(kappa_new)) * ds
    if abs(total) > 1e-6:
        kappa_new = kappa_new * (sign * 2.0 * np.pi / abs(total))

    return kappa_new


def _compute_curvature(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    フレネ＝セレ公式で曲率を再計算する（周期中央差分）。
    κ = (x' z'' − z' x'') / (x'^2 + z'^2)^(3/2)
    """
    # 周期境界条件を考慮した中央差分
    dx = (np.roll(x, -1) - np.roll(x, 1)) / 2.0
    dz = (np.roll(z, -1) - np.roll(z, 1)) / 2.0
    ddx = np.roll(x, -1) - 2.0 * x + np.roll(x, 1)
    ddz = np.roll(z, -1) - 2.0 * z + np.roll(z, 1)
    denom = (dx**2 + dz**2) ** 1.5
    return np.where(denom > 1e-10, (dx * ddz - dz * ddx) / denom, 0.0)


def curvature_to_coords(
    kappa: np.ndarray,
    ds: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    曲率プロファイルから 2D 座標を生成する。

    処理手順:
      1. |κ| ≤ 1/8 にクリッピング（最小半径 8 m を保証）
      2. ∑κ·ds = ±2π にスケーリング（接線角クロージャ）
      3. フレネ＝セレ積分（N+1 点）
      4. 線形ドリフト補正で x[N] → x[0]（位置クロージャ強制）
      5. 重心を原点に中心化
      6. 最終座標から曲率を再計算

    Parameters
    ----------
    kappa : 曲率プロファイル（N 点、単位: 1/m）
    ds    : 弧長間隔（m）、デフォルト 1.0

    Returns
    -------
    x, z, curvature : 各 N 点の配列
    """
    N = len(kappa)

    # ---- Step 1: 高周波ノイズ除去（周期境界ガウス平滑化） ----
    # 異なる長さのサーキットを統一長にリサンプリングする際のエイリアシングと、
    # PCA 係数のガウスサンプリングが生む短周期振動を除去する
    kappa = gaussian_filter1d(kappa, sigma=_SMOOTH_SIGMA, mode="wrap")

    # ---- Step 2: 回転方向を決定し、反復クリップ＋スケーリング ----
    # 平滑化後に符号を判定（CW/CCW）
    sign = 1 if float(np.sum(kappa)) >= 0 else -1

    # クリッピングとスケーリングを交互に適用して収束させる
    # （クリップ → 積分量が減少 → 再スケール → 一部が閾値超え → 再クリップ …）
    for _ in range(10):
        kappa = np.clip(kappa, -_MAX_KAPPA, _MAX_KAPPA)
        total = float(np.sum(kappa)) * ds
        if abs(total) < 1e-6:
            total = sign * 2.0 * np.pi
        kappa = kappa * (sign * 2.0 * np.pi / abs(total))
        if float(np.max(np.abs(kappa))) <= _MAX_KAPPA + 1e-9:
            break

    # ---- Step 2b: ヘアピン注入（ヘアピンが存在しない場合のみ） ----
    kappa = _ensure_hairpin(kappa, sign, ds)

    # ---- Step 3: フレネ＝セレ積分（N+1 点を生成） ----
    # θ[0] = 0,  θ[i+1] = θ[i] + κ[i]·ds  →  θ[N] = ±2π
    theta = np.zeros(N + 1)
    theta[1:] = np.cumsum(kappa) * ds

    # x[0] = 0,  x[i+1] = x[i] + cos(θ[i])·ds
    x = np.zeros(N + 1)
    z = np.zeros(N + 1)
    x[1:] = np.cumsum(np.cos(theta[:N])) * ds
    z[1:] = np.cumsum(np.sin(theta[:N])) * ds

    # ---- Step 4: 線形ドリフト補正で x[N] = x[0] = 0 を強制 ----
    # 補正量は終点の誤差を 0→1 のランプで全点に分散させる
    t = np.arange(N + 1) / N   # 0.0, 1/N, 2/N, ..., 1.0
    x -= t * x[N]
    z -= t * z[N]
    # x[N] が正確に 0 になったので、N 番目の点（= 先頭点）を除いて N 点を出力
    x = x[:N]
    z = z[:N]

    # ---- Step 5: 重心を原点に中心化 ----
    x -= x.mean()
    z -= z.mean()

    # ---- Step 6: 最終曲率を再計算 ----
    curvature = _compute_curvature(x, z)

    return x, z, curvature
