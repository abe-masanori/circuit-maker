#!/usr/bin/env python3
"""
共通前処理スクリプト

train_data/ の各サーキットに前処理を適用し、train_data_prep/ に出力する。
プロジェクトルートから実行すること:
    python preprocess/preprocess.py
"""

import sys
import numpy as np
import pandas as pd
from scipy.interpolate import splprep, splev
from pathlib import Path

# ============================================================
# パラメータ
# ============================================================
DUPLICATE_THRESHOLD_M = 0.05   # 重複点とみなす距離閾値 (m)
JUMP_THRESHOLD_M      = 10.0   # 跳び点とみなす距離閾値 (m)
SMOOTHING_FACTOR      = 0.5    # スプライン平滑化強度 (点数に対する倍率、大きいほど強い)
RESAMPLE_INTERVAL_M   = 1.0    # リサンプリング間隔 (m)
CLOSURE_TOLERANCE_M   = 2.0    # 閉ループ許容誤差 (m)
DENSE_SAMPLE_FACTOR   = 20     # 弧長推定用の高密度サンプル倍率

TRAIN_DATA_DIR = Path("train_data")
OUTPUT_DIR     = Path("train_data_prep")


# ============================================================
# Step 1: 読み込み
# ============================================================
def load_circuit(filepath: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """ログファイルからサーキット名と x, z 座標を読み込む。"""
    with open(filepath, encoding="utf-8") as f:
        circuit_name = f.readline().split(":", 1)[1].strip()
    df = pd.read_csv(filepath, sep="\t", skiprows=6)
    return df["x"].values.astype(float), df["z"].values.astype(float), circuit_name


# ============================================================
# Step 2: 外れ値・重複点の除去
# ============================================================
def remove_outliers(
    x: np.ndarray,
    z: np.ndarray,
    dup_thresh: float = DUPLICATE_THRESHOLD_M,
    jump_thresh: float = JUMP_THRESHOLD_M,
) -> tuple[np.ndarray, np.ndarray, int]:
    """隣接点間距離が閾値外の点を除去する。"""
    dists = np.sqrt(np.diff(x) ** 2 + np.diff(z) ** 2)
    keep = np.concatenate([[True], (dists >= dup_thresh) & (dists <= jump_thresh)])
    n_removed = int(np.sum(~keep))
    return x[keep], z[keep], n_removed


# ============================================================
# Step 3-4: 周期スムージングスプライン + 等弧長リサンプリング
# ============================================================
def smooth_and_resample(
    x: np.ndarray,
    z: np.ndarray,
    smoothing_factor: float = SMOOTHING_FACTOR,
    interval: float = RESAMPLE_INTERVAL_M,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    周期スムージングスプラインを適用し、等弧長リサンプリングを行う。

    Returns:
        x_resampled, z_resampled, total_length_m
    """
    n = len(x)
    if n < 10:
        raise ValueError(f"点数が少なすぎます: {n}点")

    s = n * smoothing_factor

    # 周期スプラインフィット (per=True で端点を滑らかに接続)
    tck, _ = splprep([x, z], s=s, per=True, k=3, quiet=1)

    # 高密度サンプルで弧長を推定
    n_dense = n * DENSE_SAMPLE_FACTOR
    u_dense = np.linspace(0, 1, n_dense, endpoint=False)
    pts = np.array(splev(u_dense, tck))

    # 各区間の長さ（最後の区間は周回のつなぎ目）
    dx = np.diff(pts[0])
    dz = np.diff(pts[1])
    dx = np.append(dx, pts[0][0] - pts[0][-1])
    dz = np.append(dz, pts[1][0] - pts[1][-1])
    seg_lengths = np.sqrt(dx ** 2 + dz ** 2)
    total_length = float(np.sum(seg_lengths))

    # 累積弧長 → 正規化弧長パラメータ [0, 1]
    cum_arc = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    norm_arc = cum_arc / total_length  # shape: (n_dense + 1,)

    # 等間隔弧長位置でのスプラインパラメータ u を逆補間
    n_resample = max(int(round(total_length / interval)), 10)
    target_arc = np.linspace(0, 1, n_resample, endpoint=False)
    u_with_end = np.append(u_dense, 1.0)
    target_u = np.interp(target_arc, norm_arc, u_with_end)

    result = np.array(splev(target_u, tck))
    return result[0], result[1], total_length


# ============================================================
# Step 5: 閉ループ確認（周期スプラインのため自動的に閉じている）
# ============================================================
def check_closure(x: np.ndarray, z: np.ndarray) -> float:
    """終点と先頭点の距離を返す。"""
    return float(np.sqrt((x[-1] - x[0]) ** 2 + (z[-1] - z[0]) ** 2))


# ============================================================
# Step 6: 中心化
# ============================================================
def center(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """重心を原点に移動する。スケールは変更しない。"""
    return x - np.mean(x), z - np.mean(z)


# ============================================================
# Step 7: 曲率計算
# ============================================================
def compute_curvature(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    フレネ＝セレ公式で曲率 κ を計算する。
    正 = 左旋回、負 = 右旋回。単位: 1/m。
    """
    dx  = np.gradient(x)
    dz  = np.gradient(z)
    ddx = np.gradient(dx)
    ddz = np.gradient(dz)
    denom = (dx ** 2 + dz ** 2) ** 1.5
    denom = np.where(denom < 1e-10, 1e-10, denom)
    return (dx * ddz - dz * ddx) / denom


# ============================================================
# Step 8: 品質チェック
# ============================================================
def quality_check(length_m: float, n_points: int) -> tuple[bool, str]:
    """品質チェックを実施し (合否, メッセージ) を返す。"""
    issues = []
    if length_m < 3000:
        issues.append(f"全長 {length_m:.0f}m < 3000m")
    if length_m > 10000:
        issues.append(f"全長 {length_m:.0f}m > 10000m")
    if n_points < 500:
        issues.append(f"点数 {n_points} < 500")
    return len(issues) == 0, "; ".join(issues)


# ============================================================
# ファイル名生成
# ============================================================
def make_output_filename(src_path: Path, circuit_name: str) -> str:
    """出力ファイル名を生成する。例: #001_imola.csv"""
    serial = src_path.name.split("_")[0]   # "#001"
    safe_name = circuit_name.replace(" ", "_").replace("/", "-")
    return f"{serial}_{safe_name}.csv"


# ============================================================
# 1ファイルの処理
# ============================================================
def process_file(src_path: Path, output_dir: Path) -> dict:
    """1サーキットファイルを処理して統計辞書を返す。"""
    print(f"  {src_path.name}")

    x, z, circuit_name = load_circuit(src_path)

    x, z, n_removed = remove_outliers(x, z)
    if n_removed > 0:
        print(f"    外れ値除去: {n_removed}点")

    x, z, length_m = smooth_and_resample(x, z)

    closure_dist = check_closure(x, z)
    if closure_dist >= CLOSURE_TOLERANCE_M:
        print(f"    ⚠ 閉ループ誤差: {closure_dist:.2f}m")

    x, z = center(x, z)

    curvature = compute_curvature(x, z)

    ok, note = quality_check(length_m, len(x))
    if not ok:
        print(f"    ⚠ 品質チェック: {note}")

    # CSV 出力
    out_name = make_output_filename(src_path, circuit_name)
    df_out = pd.DataFrame({"x": x, "z": z, "curvature": curvature})
    df_out.to_csv(output_dir / out_name, sep="\t", index=False, float_format="%.4f")

    abs_kappa_max = float(np.abs(curvature).max())
    return {
        "file":          out_name,
        "circuit":       circuit_name,
        "n_points":      len(x),
        "length_m":      round(length_m, 1),
        "x_range_m":     round(float(x.max() - x.min()), 1),
        "z_range_m":     round(float(z.max() - z.min()), 1),
        "curvature_max": round(float(curvature.max()), 6),
        "curvature_min": round(float(curvature.min()), 6),
        "radius_min_m":  round(1.0 / abs_kappa_max if abs_kappa_max > 1e-6 else 9999.0, 1),
        "quality_ok":    ok,
        "quality_note":  note,
    }


# ============================================================
# メイン
# ============================================================
def main():
    output_dir = OUTPUT_DIR
    output_dir.mkdir(exist_ok=True)

    log_files = sorted(TRAIN_DATA_DIR.glob("*.log"))
    if not log_files:
        print(f"エラー: {TRAIN_DATA_DIR}/ にログファイルが見つかりません。")
        sys.exit(1)

    print(f"{len(log_files)} 件のサーキットを処理します。\n")

    records = []
    errors = []
    for path in log_files:
        try:
            record = process_file(path, output_dir)
            records.append(record)
        except Exception as e:
            print(f"    エラー: {e}")
            errors.append({"file": path.name, "error": str(e)})

    summary_path = output_dir / "summary.csv"
    pd.DataFrame(records).to_csv(summary_path, sep="\t", index=False)

    print(f"\n完了: {len(records)} 件を {output_dir}/ に出力しました。")
    if errors:
        print(f"エラー: {len(errors)} 件の処理に失敗しました。")
        for e in errors:
            print(f"  {e['file']}: {e['error']}")
    print(f"サマリー: {summary_path}")


if __name__ == "__main__":
    main()
