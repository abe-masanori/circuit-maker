# 曲率プロファイルモデル

サーキットを「弧長に対する曲率」のグラフとして表現し、PCA + 多変量ガウス分布で学習・生成する。

## アルゴリズム概要

1. **学習** (`train.py`): 40サーキットの曲率プロファイルを共通長（5000点）にリサンプリングし、PCA で次元削減後、PCA係数に多変量ガウス分布をフィット
2. **生成** (`generate.py`): ガウス分布からサンプリング → 逆PCA → 曲率プロファイル復元 → フレネ＝セレ積分で座標に変換

## 実行手順

```bash
# 仮想環境をアクティベート
source .venv/bin/activate

# 学習（前処理済みデータが train_data_prep/ に存在する必要あり）
python curvature_profile/train.py

# 生成（10件）
python curvature_profile/generate.py

# 生成（件数・シード指定）
python curvature_profile/generate.py --n 50 --seed 42
```

## ファイル構成

```
curvature_profile/
├── model.py          # CurvatureProfileModel クラス
├── reconstruct.py    # curvature_to_coords 関数
├── train.py          # 学習スクリプト → model_params/params.npz
├── generate.py       # 生成スクリプト → outputs/YYYYMMDD_HHMMSS/
├── model_params/
│   └── params.npz    # 学習済みパラメータ（train.py が生成）
└── outputs/
    └── YYYYMMDD_HHMMSS/
        ├── generated_001.tsv
        ├── ...
        └── index.tsv
```

## 主なパラメータ（train.py 内定数）

| パラメータ | デフォルト | 説明 |
|-----------|-----------|------|
| `N_COMPONENTS` | 20 | PCA 主成分数 |
| `RESAMPLE_LENGTH` | 5000 | 学習時の統一点数 |
