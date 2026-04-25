# 可視化スクリプト

生成済みサーキット（または前処理済みデータ）を PNG 画像に変換する。  
TSV ファイルと同じディレクトリに同名の PNG を出力する。

## 必要なライブラリ

既存の `.venv` に追加でインストールする。

```bash
pip install matplotlib
```

## 実行方法

プロジェクトルートから実行する。

```bash
# 1ファイルを指定
python visualize/visualize.py path/to/generated_001.tsv

# ディレクトリを指定（中の全 tsv を処理）
python visualize/visualize.py path/to/outputs/20240101_120000/

# 引数なし → train_data_prep/ を処理
python visualize/visualize.py
```

## 出力

```
outputs/20240101_120000/
├── generated_001.tsv
├── generated_001.png   ← 出力される PNG
├── generated_002.tsv
├── generated_002.png
└── index.tsv
```

## 図の構成

```
┌──────────────────────────────┬──────────────┐
│                              │  PASS / FAIL │
│   サーキットマップ            │  ─────────── │
│   （曲率で色分け）            │  Length      │
│                              │  Corners     │
│   ◎ = スタート地点            │  Min radius  │
│   → = 進行方向               │  Max straight│
│                        [cb]  │  Aspect ratio│
├──────────────────────────────┴──────────────┤
│   曲率プロファイル（弧長 vs κ）               │
└─────────────────────────────────────────────┘
```

### カラーマップ

| 色 | 区間 | 意味 |
|----|------|------|
| 青 | R > 200m | ストレート・高速コーナー |
| 黄 | 50m < R ≤ 200m | 中速コーナー |
| 赤 | R ≤ 50m | 低速コーナー・ヘアピン |

曲率プロファイルには R=25m（ヘアピン閾値）と R=200m（コーナー/ストレート境界）の破線を表示する。
