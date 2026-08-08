#!/usr/bin/env python3
"""
サーキット可視化スクリプト

使い方 (プロジェクトルートから実行):
  python visualize/visualize.py path/to/generated_001.tsv   # 1ファイル
  python visualize/visualize.py path/to/run_dir/            # ディレクトリ内を一括処理
  python visualize/visualize.py                             # train_data_prep/ を処理
"""

from __future__ import annotations

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")  # ディスプレイ不要のバックエンド
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.ticker import MultipleLocator
from pathlib import Path

sys.path.append(str(Path(__file__).parents[1]))
from validate.validate import load_circuit, validate

# ============================================================
# 定数
# ============================================================
# カラーマップ: 青（ストレート） → 黄（中速） → 赤（ヘアピン）
_CMAP      = plt.cm.RdYlBu_r
_KAPPA_MAX = 1.0 / 50.0        # R=50m を上限（赤）とする
_NORM      = plt.Normalize(vmin=0, vmax=_KAPPA_MAX)

_COLORBAR_KAPPAS  = [0, 1 / 200, 1 / 100, 1 / 50]
_COLORBAR_LABELS  = ["Straight\n(R>200m)", "R=200m", "R=100m", "R≤50m"]

_HAIRPIN_KAPPA    = 1.0 / 25.0   # ヘアピン閾値
_CORNER_KAPPA     = 1.0 / 200.0  # コーナー/ストレート境界

_FIG_SIZE = (12, 9)
_DPI      = 100


# ============================================================
# 内部描画関数
# ============================================================
def _colored_lc(
    x: np.ndarray,
    y: np.ndarray,
    kappa: np.ndarray,
    linewidth: float = 2.0,
) -> LineCollection:
    """座標配列から曲率で色付けした LineCollection を返す。"""
    pts  = np.array([x, y]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc   = LineCollection(segs, cmap=_CMAP, norm=_NORM, linewidth=linewidth)
    lc.set_array(np.abs(kappa[:-1]))
    return lc


def _draw_map(ax: plt.Axes, x: np.ndarray, z: np.ndarray, curvature: np.ndarray) -> None:
    """サーキットマップパネルを描画する。"""
    # サーキットパス（曲率で色付け）
    ax.add_collection(_colored_lc(x, z, curvature, linewidth=2.5))

    # スタート地点マーカー
    ax.plot(x[0], z[0], "o", color="white", markersize=9, zorder=5,
            markeredgecolor="black", markeredgewidth=1.5)

    # 進行方向の矢印（最初の 30m 分）
    n_arrow = min(30, len(x) - 1)
    ax.annotate(
        "", xy=(x[n_arrow], z[n_arrow]), xytext=(x[0], z[0]),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.5),
        zorder=6,
    )

    # 軸設定
    margin = max(x.max() - x.min(), z.max() - z.min()) * 0.08
    ax.set_xlim(x.min() - margin, x.max() + margin)
    ax.set_ylim(z.min() - margin, z.max() + margin)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.yaxis.set_major_locator(MultipleLocator(500))
    ax.set_xlabel("x  [m]  (East →)", fontsize=9)
    ax.set_ylabel("z  [m]  (South →)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(True, color="#cccccc", linewidth=0.5, linestyle="--")

    # カラーバー（半径ラベル付き）
    sm = plt.cm.ScalarMappable(cmap=_CMAP, norm=_NORM)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_ticks(_COLORBAR_KAPPAS)
    cbar.set_ticklabels(_COLORBAR_LABELS)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("Corner radius", fontsize=8)


def _draw_stats(ax: plt.Axes, result: dict) -> None:
    """指標パネルを描画する。"""
    ax.axis("off")

    # Pass / Fail バッジ
    passed      = result["pass"]
    badge_color = "#4caf50" if passed else "#f44336"
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.05, 0.88), 0.90, 0.10,
        boxstyle="round,pad=0.02",
        facecolor=badge_color, edgecolor="none",
        transform=ax.transAxes, clip_on=False, zorder=3,
    ))
    ax.text(0.50, 0.93, "PASS" if passed else "FAIL",
            ha="center", va="center", fontsize=16, fontweight="bold",
            color="white", transform=ax.transAxes, zorder=4)

    # 指標行
    rows = [
        ("Length",        f"{result['length_m']:.0f} m"),
        ("Corners",       str(result["n_corners"])),
        ("Min radius",    f"{result['min_radius_m']:.1f} m"),
        ("Max straight",  f"{result['max_straight_m']:.0f} m"),
        ("Aspect ratio",  f"{result['aspect_ratio']:.2f}"),
        ("Closed",        "Yes" if result["is_closed"] else "No"),
        ("Intersect",     "Yes" if result["has_intersection"] else "No"),
    ]
    y0, row_h = 0.80, 0.09
    for i, (label, value) in enumerate(rows):
        yc = y0 - i * row_h
        ax.add_patch(mpatches.Rectangle(
            (0.0, yc - row_h * 0.5), 1.0, row_h,
            facecolor="#f5f5f5" if i % 2 == 0 else "white",
            edgecolor="none", transform=ax.transAxes, clip_on=False,
        ))
        ax.text(0.05, yc, label, ha="left", va="center", fontsize=8.5,
                color="#555555", transform=ax.transAxes)
        ax.text(0.95, yc, value, ha="right", va="center", fontsize=8.5,
                fontweight="bold", transform=ax.transAxes)

    # 不合格理由（ある場合のみ）
    if not passed and result["note"]:
        note = result["note"]
        if len(note) > 120:
            note = note[:117] + "..."
        ax.text(0.50, 0.02, note,
                ha="center", va="bottom", fontsize=6.5, color="#c62828",
                transform=ax.transAxes, wrap=True)


def _draw_curvature_profile(
    ax: plt.Axes, x: np.ndarray, z: np.ndarray, curvature: np.ndarray
) -> None:
    """曲率プロファイルパネルを描画する。"""
    # 弧長計算
    arc = np.concatenate([[0.0], np.cumsum(np.sqrt(np.diff(x) ** 2 + np.diff(z) ** 2))])
    total_len = arc[-1]

    # 曲率で色付けした折れ線
    ax.add_collection(_colored_lc(arc, curvature, curvature, linewidth=1.5))

    # y 軸範囲
    kappa_peak = max(float(np.abs(curvature).max()) * 1.15, _HAIRPIN_KAPPA * 1.5)
    ax.set_xlim(0, total_len)
    ax.set_ylim(-kappa_peak, kappa_peak)

    # 閾値の破線
    for kappa_th, alpha in [(_HAIRPIN_KAPPA, 0.9), (_CORNER_KAPPA, 0.6)]:
        ax.axhline( kappa_th, color="gray", linewidth=0.8, linestyle="--", alpha=alpha)
        ax.axhline(-kappa_th, color="gray", linewidth=0.8, linestyle="--", alpha=alpha)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)

    # 軸設定
    ax.set_xlabel("Arc length  [m]", fontsize=9)
    ax.set_ylabel("Curvature κ  [1/m]", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.grid(True, axis="x", color="#dddddd", linewidth=0.5, linestyle="--")

    # 右軸に半径ラベル
    all_radii = [25, 50, 100, 200]
    tick_k     = [1 / r for r in all_radii if 1 / r <= kappa_peak]
    tick_pos   = [k for k in tick_k] + [-k for k in tick_k]
    tick_lab   = [f"R={int(1/k)}m" for k in tick_k] * 2
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(tick_pos)
    ax2.set_yticklabels(tick_lab)
    ax2.tick_params(labelsize=7)


# ============================================================
# 公開 API
# ============================================================
def visualize_file(tsv_path: Path) -> None:
    """1つの tsv ファイルを可視化し、同じディレクトリに PNG を保存する。"""
    x, z, curvature = load_circuit(tsv_path)
    result = validate(x, z, curvature)

    fig = plt.figure(figsize=_FIG_SIZE, dpi=_DPI)
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[3, 1],
        height_ratios=[3, 1],
        hspace=0.35, wspace=0.30,
        left=0.07, right=0.97,
        top=0.93, bottom=0.07,
    )
    ax_map   = fig.add_subplot(gs[0, 0])
    ax_stats = fig.add_subplot(gs[0, 1])
    ax_curv  = fig.add_subplot(gs[1, :])

    _draw_map(ax_map, x, z, curvature)
    _draw_stats(ax_stats, result)
    _draw_curvature_profile(ax_curv, x, z, curvature)

    badge = "PASS" if result["pass"] else "FAIL"
    fig.suptitle(
        f"{tsv_path.name}   [{badge}]   {result['length_m']:.0f} m  |  "
        f"{result['n_corners']} corners  |  min R {result['min_radius_m']:.0f} m",
        fontsize=10, fontweight="bold", y=0.975,
    )

    png_path = tsv_path.with_suffix(".png")
    fig.savefig(png_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  {tsv_path.name}  →  {png_path.name}  [{badge}]")


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) >= 2 else Path("train_data_prep")

    if target.is_file():
        visualize_file(target)

    elif target.is_dir():
        tsv_files = sorted(
            f for f in target.glob("*.tsv") if not f.name.startswith("index")
        )
        if not tsv_files:
            print(f"警告: {target} に対象の tsv ファイルが見つかりません。")
            sys.exit(1)
        print(f"{len(tsv_files)} 件を処理します: {target}\n")
        errors = []
        for f in tsv_files:
            try:
                visualize_file(f)
            except Exception as e:
                print(f"  エラー ({f.name}): {e}")
                errors.append(f.name)
        print(f"\n完了。エラー: {len(errors)} 件" if errors else "\n完了。")

    else:
        print(f"エラー: {target} が見つかりません。")
        sys.exit(1)


if __name__ == "__main__":
    main()
