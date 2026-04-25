# 共通前処理

`train_data/` の40サーキットに前処理を適用し、`train_data_prep/` に出力するスクリプト。  
処理の詳細仕様は `preprocess_spec.md` を参照。

## 必要なライブラリ

プロジェクトルートで venv を作成し、以下をインストールする。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy
```

## 実行方法

**プロジェクトルートから**実行する（`train_data/` への相対パスのため）。

```bash
source .venv/bin/activate
python preprocess/preprocess.py
```

## 出力

```
train_data_prep/
├── #001_imola.csv          # 前処理済みサーキットデータ（タブ区切り）
├── #002_estoril.csv
├── ...
└── summary.csv             # 全サーキットの統計サマリー
```

### 各サーキット CSV のカラム

| カラム | 単位 | 内容 |
|--------|------|------|
| `x` | m | 中心化後の東西座標（東が正） |
| `z` | m | 中心化後の南北座標（南が正） |
| `curvature` | 1/m | 曲率 κ（正=左旋回、負=右旋回） |

## パラメータの変更

`preprocess.py` 冒頭の定数を編集する。

| 定数 | デフォルト | 説明 |
|------|-----------|------|
| `DUPLICATE_THRESHOLD_M` | 0.05 m | 重複点とみなす距離閾値 |
| `JUMP_THRESHOLD_M` | 10.0 m | 跳び点とみなす距離閾値 |
| `SMOOTHING_FACTOR` | 0.5 | スプライン平滑化強度（点数に対する倍率） |
| `RESAMPLE_INTERVAL_M` | 1.0 m | リサンプリング間隔 |
| `CLOSURE_TOLERANCE_M` | 2.0 m | 閉ループ警告の閾値 |
