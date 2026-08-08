#!/usr/bin/env python3
"""
バリデーションモジュール

生成サーキットが circuit_characteristic.md の条件を満たすかチェックする。
各アルゴリズムのスクリプトからインポートして使用する。

使い方:
    import sys
    sys.path.append(str(Path(__file__).parents[1]))
    from validate.validate import validate, build_index, load_circuit
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

# ============================================================
# 判定基準 (circuit_characteristic.md 準拠)
# ============================================================
SPEC = {
    "length_min_m":            3500.0,
    "length_max_m":            7000.0,
    "n_corners_min":           12,
    "n_corners_max":           23,
    "min_radius_min_m":        8.0,
    "hairpin_radius_max_m":    25.0,   # R ≤ 25m をヘアピンとみなす
    "hairpin_min_count":       1,
    "straight_min_m":          600.0,
    "straight_max_m":          1500.0,
    "closure_tol_m":           2.0,
    "max_intersections":       1,
    "min_aspect_ratio":        1.3,
    "max_aspect_ratio":        4.0,
    "rotation_area_ratio_min": 0.10,   # 符号付き面積 / バウンディングボックス面積
}

# コーナー / ストレート判定の閾値
_CORNER_KAPPA_THRESH = 1.0 / 200.0  # |κ| > 1/200 → コーナー（R < 200m）
_MIN_CORNER_PTS      = 15           # コーナーとして認識する最小点数（= 最小長さ m）
_MIN_STRAIGHT_PTS    = 50           # ストレートとして認識する最小点数
_SMOOTH_WINDOW       = 11           # 曲率平滑化ウィンドウ幅（奇数）


# ============================================================
# 内部ユーティリティ
# ============================================================
def _smooth(signal: np.ndarray, window: int = _SMOOTH_WINDOW) -> np.ndarray:
    """周期端を考慮した移動平均平滑化。"""
    pad = window // 2
    padded = np.concatenate([signal[-pad:], signal, signal[:pad]])
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def _find_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    """
    True の連続領域を (start, end) のリストで返す。end は最終インデックス+1。
    先頭と末尾が連続している場合（周期的接続）は 1 つの領域にマージする。
    """
    N = len(mask)
    regions: list[tuple[int, int]] = []
    i = 0
    while i < N:
        if mask[i]:
            j = i + 1
            while j < N and mask[j]:
                j += 1
            regions.append((i, j))
            i = j
        else:
            i += 1

    # 先頭と末尾の領域をマージ
    if len(regions) >= 2 and regions[0][0] == 0 and regions[-1][1] == N:
        start_len = regions[0][1] - regions[0][0]
        end_len   = regions[-1][1] - regions[-1][0]
        regions[0] = (0, start_len + end_len)
        regions.pop()

    return regions


# ============================================================
# 各指標の計算（内部関数）
# ============================================================
def _compute_length(x: np.ndarray, z: np.ndarray) -> float:
    """全長（m）を計算する。終点→先頭のセグメントも含む。"""
    dx = np.diff(x)
    dz = np.diff(z)
    wrap_d = np.sqrt((x[0] - x[-1]) ** 2 + (z[0] - z[-1]) ** 2)
    return float(np.sum(np.sqrt(dx**2 + dz**2))) + float(wrap_d)


def _count_corners(kappa: np.ndarray) -> int:
    """コーナー数を返す。"""
    mask = np.abs(kappa) > _CORNER_KAPPA_THRESH
    return sum(1 for s, e in _find_regions(mask) if (e - s) >= _MIN_CORNER_PTS)


def _compute_min_radius(kappa: np.ndarray) -> float:
    """最小コーナー半径（m）を返す。"""
    max_kappa = float(np.abs(kappa).max())
    return round(1.0 / max_kappa, 2) if max_kappa > 1e-6 else 9999.0


def _count_hairpins(kappa: np.ndarray, radius_max: float) -> int:
    """ヘアピン（R ≤ radius_max）の数を返す。"""
    thresh = 1.0 / radius_max
    mask = np.abs(kappa) >= thresh
    return sum(1 for s, e in _find_regions(mask) if (e - s) >= _MIN_CORNER_PTS)


def _compute_max_straight(kappa: np.ndarray) -> float:
    """最長ストレート（m）を返す。"""
    mask = np.abs(kappa) <= _CORNER_KAPPA_THRESH
    regions = _find_regions(mask)
    if not regions:
        return 0.0
    valid = [(s, e) for s, e in regions if (e - s) >= _MIN_STRAIGHT_PTS]
    return float(max((e - s) for s, e in valid)) if valid else 0.0


def _check_closure(x: np.ndarray, z: np.ndarray) -> tuple[bool, float]:
    """(閉ループか, 終点と先頭の距離m) を返す。"""
    dist = float(np.sqrt((x[-1] - x[0]) ** 2 + (z[-1] - z[0]) ** 2))
    return dist < SPEC["closure_tol_m"], round(dist, 3)


def _count_self_intersections(x: np.ndarray, z: np.ndarray) -> int:
    """
    自己交差の数を返す（非隣接セグメントペアを全検査）。
    外積を使ったセグメント交差判定を numpy で行列化してバッチ処理する。
    """
    N = len(x)
    bx = np.roll(x, -1)
    bz = np.roll(z, -1)

    count = 0
    for i in range(N):
        # 隣接セグメントと折返しセグメントを除外
        j_start = i + 2
        j_end   = (N - 1) if (i == 0) else N
        if j_start >= j_end:
            continue

        j = np.arange(j_start, j_end)

        # セグメント i の方向ベクトル
        d1x = bx[i] - x[i]
        d1z = bz[i] - z[i]

        # セグメント j の方向ベクトル（配列）
        d2x = bx[j] - x[j]
        d2z = bz[j] - z[j]

        # 分母: cross(d1, d2)
        denom = d1x * d2z - d1z * d2x  # (M,)
        nz    = np.abs(denom) > 1e-10

        if not np.any(nz):
            continue

        # j の始点 - i の始点
        wx = x[j] - x[i]
        wz = z[j] - z[i]

        safe = np.where(nz, denom, 1.0)
        t = (wx * d2z - wz * d2x) / safe
        u = (wx * d1z - wz * d1x) / safe

        eps = 1e-9
        hit = nz & (t > eps) & (t < 1.0 - eps) & (u > eps) & (u < 1.0 - eps)
        count += int(np.sum(hit))

    return count


def _compute_aspect_ratio(x: np.ndarray, z: np.ndarray) -> float:
    """バウンディングボックスの縦横比（長辺 / 短辺）を返す。"""
    dx = float(x.max() - x.min())
    dz = float(z.max() - z.min())
    shorter = min(dx, dz)
    return round(max(dx, dz) / shorter, 3) if shorter > 1.0 else 9999.0


def _check_rotation(x: np.ndarray, z: np.ndarray) -> tuple[bool, str]:
    """
    回転方向の一貫性をチェックする。
    符号付き面積（ shoelace 公式）がバウンディングボックス面積の
    rotation_area_ratio_min 倍以上あれば一貫していると判定する。
    """
    signed_area = 0.5 * float(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z))
    bbox_area   = float((x.max() - x.min()) * (z.max() - z.min()))
    ratio       = abs(signed_area) / bbox_area if bbox_area > 1.0 else 0.0
    consistent  = ratio >= SPEC["rotation_area_ratio_min"]
    direction   = "CCW（反時計回り）" if signed_area > 0 else "CW（時計回り）"
    return consistent, direction


# ============================================================
# 公開 API
# ============================================================
def load_circuit(
    filepath: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    tsv ファイルから (x, z, curvature) を読み込む。
    前処理済み（train_data_prep/）または生成済みファイルに対応する。
    """
    df = pd.read_csv(filepath, sep="\t")
    return df["x"].values.astype(float), df["z"].values.astype(float), df["curvature"].values.astype(float)


def validate(
    x: np.ndarray,
    z: np.ndarray,
    curvature: np.ndarray,
) -> dict:
    """
    サーキットデータを検証し、結果を辞書で返す。

    Parameters
    ----------
    x, z : 中心化済みの座標配列（単位: m）
    curvature : 曲率配列（単位: 1/m）

    Returns
    -------
    dict with keys:
        n_points, length_m, n_corners, min_radius_m, max_straight_m,
        aspect_ratio, is_closed, has_intersection, pass, note
    """
    kappa = _smooth(curvature)

    length_m     = _compute_length(x, z)
    n_corners    = _count_corners(kappa)
    min_radius   = _compute_min_radius(kappa)
    n_hairpins   = _count_hairpins(kappa, SPEC["hairpin_radius_max_m"])
    max_straight = _compute_max_straight(kappa)
    is_closed, closure_dist = _check_closure(x, z)
    n_intersect  = _count_self_intersections(x, z)
    aspect_ratio = _compute_aspect_ratio(x, z)
    rot_ok, _    = _check_rotation(x, z)

    S = SPEC
    issues: list[str] = []

    if not (S["length_min_m"] <= length_m <= S["length_max_m"]):
        issues.append(f"全長 {length_m:.0f}m（許容: {S['length_min_m']:.0f}〜{S['length_max_m']:.0f}m）")
    if not (S["n_corners_min"] <= n_corners <= S["n_corners_max"]):
        issues.append(f"コーナー数 {n_corners}（許容: {S['n_corners_min']}〜{S['n_corners_max']}）")
    if min_radius < S["min_radius_min_m"]:
        issues.append(f"最小半径 {min_radius:.1f}m < {S['min_radius_min_m']}m")
    if n_hairpins < S["hairpin_min_count"]:
        issues.append(f"ヘアピンなし（R≤{S['hairpin_radius_max_m']:.0f}mのコーナーが必要）")
    if not (S["straight_min_m"] <= max_straight <= S["straight_max_m"]):
        issues.append(f"最長ストレート {max_straight:.0f}m（許容: {S['straight_min_m']:.0f}〜{S['straight_max_m']:.0f}m）")
    if not is_closed:
        issues.append(f"閉ループ誤差 {closure_dist}m ≥ {S['closure_tol_m']}m")
    if n_intersect > S["max_intersections"]:
        issues.append(f"自己交差 {n_intersect}箇所（許容: {S['max_intersections']}箇所以内）")
    if aspect_ratio < S["min_aspect_ratio"]:
        issues.append(f"アスペクト比 {aspect_ratio:.2f} < {S['min_aspect_ratio']:.1f}")
    if aspect_ratio > S["max_aspect_ratio"]:
        issues.append(f"アスペクト比 {aspect_ratio:.2f} > {S['max_aspect_ratio']:.1f}")
    if not rot_ok:
        issues.append("回転方向が不一致（8の字形の可能性）")

    return {
        "n_points":        len(x),
        "length_m":        round(length_m, 1),
        "n_corners":       n_corners,
        "min_radius_m":    min_radius,
        "max_straight_m":  round(max_straight, 1),
        "aspect_ratio":    aspect_ratio,
        "is_closed":       is_closed,
        "has_intersection": n_intersect > 0,
        "pass":            len(issues) == 0,
        "note":            "; ".join(issues),
    }


def build_index(run_dir: str | Path) -> None:
    """
    run_dir 内の全 generated_*.tsv を検証し index.tsv を生成（上書き）する。

    Parameters
    ----------
    run_dir : 実行ディレクトリ（例: outputs/20240101_120000/）
    """
    run_dir   = Path(run_dir)
    tsv_files = sorted(run_dir.glob("generated_*.tsv"))

    if not tsv_files:
        print(f"警告: {run_dir} に generated_*.tsv が見つかりません。")
        return

    try:
        generated_at = datetime.strptime(run_dir.name, "%Y%m%d_%H%M%S").isoformat()
    except ValueError:
        generated_at = datetime.now().isoformat()

    records = []
    for f in tsv_files:
        print(f"  検証中: {f.name}", end="", flush=True)
        x, z, curvature = load_circuit(f)
        result = validate(x, z, curvature)
        result["file"]         = f.name
        result["generated_at"] = generated_at
        records.append(result)
        print(f"  {'OK' if result['pass'] else 'NG'}")

    cols = [
        "file", "generated_at", "n_points", "length_m", "n_corners",
        "min_radius_m", "max_straight_m", "aspect_ratio",
        "is_closed", "has_intersection", "pass", "note",
    ]
    df = pd.DataFrame(records)[cols]
    index_path = run_dir / "index.tsv"
    df.to_csv(index_path, sep="\t", index=False)

    n_pass = int(df["pass"].sum())
    print(f"\nindex.tsv 生成完了: {index_path}")
    print(f"合格: {n_pass} / {len(df)} 件")
