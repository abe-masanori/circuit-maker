#!/usr/bin/env python3
"""
セグメント分解 ＋ マルコフ連鎖 — セグメント定義・分類・パス構築

セグメント種別:
  straight  |κ| < 1/200         R > 200 m
  fast      1/200 ≤ |κ| < 1/150  150 m ≤ R ≤ 200 m
  mid       1/150 ≤ |κ| < 1/50   50 m ≤ R < 150 m
  slow      1/50  ≤ |κ| < 1/25   25 m ≤ R < 50 m
  hairpin   |κ| ≥ 1/25           R < 25 m
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# ============================================================
# セグメント種別
# ============================================================
STRAIGHT = "straight"
FAST     = "fast"
MID      = "mid"
SLOW     = "slow"
HAIRPIN  = "hairpin"

SEGMENT_TYPES: list[str] = [STRAIGHT, FAST, MID, SLOW, HAIRPIN]
TYPE_INDEX: dict[str, int] = {t: i for i, t in enumerate(SEGMENT_TYPES)}

# 各種別の |κ| 上限（この値を超えると次の種別）
_KAPPA_BOUNDS = [
    1.0 / 200.0,   # straight → fast
    1.0 / 150.0,   # fast     → mid
    1.0 / 50.0,    # mid      → slow
    1.0 / 25.0,    # slow     → hairpin
]

# straight / corner 境界（= _KAPPA_BOUNDS[0]）
KAPPA_CORNER_THRESH: float = _KAPPA_BOUNDS[0]

# セグメントとして認識する最小長（m）; これ未満は前後に吸収
MIN_SEGMENT_M: int = 10


def classify_point(kappa: float) -> str:
    """1 点の |κ| からセグメント種別を返す。"""
    ak = abs(kappa)
    if ak < _KAPPA_BOUNDS[0]:
        return STRAIGHT
    if ak < _KAPPA_BOUNDS[1]:
        return FAST
    if ak < _KAPPA_BOUNDS[2]:
        return MID
    if ak < _KAPPA_BOUNDS[3]:
        return SLOW
    return HAIRPIN


def _corner_type_from_max_kappa(max_kappa: float) -> str:
    """コーナー領域の max(|κ|) からセグメント種別を決定する。"""
    if max_kappa >= _KAPPA_BOUNDS[3]:
        return HAIRPIN
    if max_kappa >= _KAPPA_BOUNDS[2]:
        return SLOW
    if max_kappa >= _KAPPA_BOUNDS[1]:
        return MID
    return FAST


# ============================================================
# Segment データクラス
# ============================================================
@dataclass
class Segment:
    seg_type: str
    arc_length: float          # セグメント弧長 (m)
    heading_change: float      # 方向変化量 (rad)。正=左旋回、負=右旋回
    mean_radius: float = 0.0   # コーナーのみ。1 / mean(|κ|)


# ============================================================
# セグメント分類
# ============================================================
def classify_segments(curvature: np.ndarray) -> list[Segment]:
    """
    曲率列（1 m/点）をセグメント列に変換する。

    Parameters
    ----------
    curvature : 前処理済み曲率配列（1 m/点）

    Returns
    -------
    セグメントのリスト
    """
    N = len(curvature)
    abs_kappa = np.abs(curvature)

    # Step 1: 各点を straight / corner に二値化
    is_corner = abs_kappa >= KAPPA_CORNER_THRESH

    # Step 2: 連続領域を切り出す
    raw_regions: list[tuple[int, int, bool]] = []  # (start, end, is_corner)
    i = 0
    while i < N:
        kind = bool(is_corner[i])
        j = i + 1
        while j < N and bool(is_corner[j]) == kind:
            j += 1
        raw_regions.append((i, j, kind))
        i = j

    # Step 3: 短すぎる領域を前後に吸収（隣と同じ種別にする）
    regions = _merge_short_regions(raw_regions, N)

    # Step 4: Segment オブジェクトに変換
    segments: list[Segment] = []
    for start, end, corner in regions:
        arc_len = float(end - start)
        kappa_seg = curvature[start:end]
        heading_change = float(np.sum(kappa_seg))  # 1 m/点 なので Σκ·ds = Σκ

        if not corner:
            seg = Segment(
                seg_type=STRAIGHT,
                arc_length=arc_len,
                heading_change=heading_change,
                mean_radius=0.0,
            )
        else:
            max_k = float(np.max(np.abs(kappa_seg)))
            mean_k = float(np.mean(np.abs(kappa_seg)))
            mean_r = 1.0 / mean_k if mean_k > 1e-9 else 9999.0
            seg = Segment(
                seg_type=_corner_type_from_max_kappa(max_k),
                arc_length=arc_len,
                heading_change=heading_change,
                mean_radius=mean_r,
            )
        segments.append(seg)

    return segments


def _merge_short_regions(
    regions: list[tuple[int, int, bool]],
    N: int,
) -> list[tuple[int, int, bool]]:
    """MIN_SEGMENT_M 未満の領域を隣に吸収する（複数回パス）。"""
    if not regions:
        return regions

    changed = True
    while changed:
        changed = False
        merged: list[tuple[int, int, bool]] = []
        i = 0
        while i < len(regions):
            s, e, k = regions[i]
            length = e - s
            if length < MIN_SEGMENT_M and len(regions) > 1:
                # 前後どちらかに合体（前を優先）
                if merged:
                    ps, pe, pk = merged[-1]
                    merged[-1] = (ps, e, pk)
                elif i + 1 < len(regions):
                    ns, ne, nk = regions[i + 1]
                    regions[i + 1] = (s, ne, nk)
                    i += 1
                    continue
                changed = True
            else:
                merged.append((s, e, k))
            i += 1
        regions = merged

    return regions


# ============================================================
# パス構築
# ============================================================
def segments_to_path(
    segments: Sequence[Segment],
    ds: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    セグメント列から 2D パスを生成する（1 m/点）。

    Parameters
    ----------
    segments : セグメント列
    ds : 点間距離 (m)

    Returns
    -------
    x, z : 座標配列（重心未中心化）
    """
    all_x: list[float] = [0.0]
    all_z: list[float] = [0.0]
    heading = 0.0  # ラジアン。東(+x)方向が 0

    for seg in segments:
        n_pts = max(1, round(seg.arc_length / ds))
        dh = seg.heading_change / n_pts  # 1 点あたりの方向変化量

        for _ in range(n_pts):
            cx = all_x[-1] + np.cos(heading) * ds
            cz = all_z[-1] + np.sin(heading) * ds
            all_x.append(cx)
            all_z.append(cz)
            heading += dh

    x = np.array(all_x[:-1], dtype=float)
    z = np.array(all_z[:-1], dtype=float)
    return x, z


# ============================================================
# 閉ループ補正（ラバーバンド法）
# ============================================================
def close_path(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    smooth-step ウェイトで終点を始点 (0,0) に引き寄せる線形補正。
    始点は変化せず、終点がちょうど (0,0) に戻る。
    """
    N = len(x)
    t = np.arange(N, dtype=float) / N
    weight = 3.0 * t**2 - 2.0 * t**3   # smooth-step: 0→0, 1→1

    correction_x = -x[-1]
    correction_z = -z[-1]

    x = x + weight * correction_x
    z = z + weight * correction_z
    return x, z


# ============================================================
# 曲率再計算（フレネ＝セレ公式、周期中央差分）
# ============================================================
def compute_curvature(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """κ = (x' z'' − z' x'') / (x'^2 + z'^2)^(3/2)"""
    dx  = (np.roll(x, -1) - np.roll(x,  1)) / 2.0
    dz  = (np.roll(z, -1) - np.roll(z,  1)) / 2.0
    ddx = np.roll(x, -1) - 2.0 * x + np.roll(x, 1)
    ddz = np.roll(z, -1) - 2.0 * z + np.roll(z, 1)
    denom = (dx**2 + dz**2) ** 1.5
    return np.where(denom > 1e-10, (dx * ddz - dz * ddx) / denom, 0.0)
