# circuit-maker

既存のレーシングサーキット（鈴鹿・スパなど）のレイアウトを学習し、新しいサーキットレイアウトを生成するプログラムを開発するプロジェクト。

## ドキュメント

- `train_data_spec.md` : 学習データ（train_data/）の仕様
- `preprocess_spec.md` : 共通前処理の仕様
- `circuit_characteristic.md` : 生成するサーキットが満たすべき条件
- `output_rules.md` : 生成データの出力ルール・フォーマット
- `algorithm_candidates.md` : 学習・生成アルゴリズムの候補一覧

## ディレクトリ構成

```
circuit-maker/
├── train_data/          # 学習データ（40サーキット、生データ）
├── train_data_prep/     # 前処理済みデータ（preprocess/ で生成）
├── preprocess/          # 共通前処理スクリプト
│   ├── preprocess.py
│   └── README.md
├── validate/            # 共通バリデーションモジュール
│   ├── validate.py
│   └── README.md
├── visualize/           # 可視化スクリプト
│   ├── visualize.py
│   └── README.md
└── <algorithm_name>/    # アルゴリズムごとにディレクトリを作成
    ├── outputs/
    │   └── YYYYMMDD_HHMMSS/   # 実行ごとのサブディレクトリ
    │       ├── generated_NNN.tsv
    │       └── index.tsv
    ├── （実装コード）
    └── README.md
```

アルゴリズムのパラメータ調整・微修正は同じディレクトリ内で行う（新ディレクトリ不要）。

## セットアップ

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy matplotlib
```

## 前処理

各アルゴリズムの実装前に一度だけ実行する。詳細は `preprocess/README.md` を参照。

```bash
python preprocess/preprocess.py
```

出力は `train_data_prep/` に保存される。各アルゴリズムはこのディレクトリのデータを読み込んで使用する。

## 生成・可視化

各アルゴリズムでサーキットを生成したあと、可視化スクリプトで PNG を確認する。

```bash
# 例: curvature_profile の最新実行結果を可視化
python visualize/visualize.py curvature_profile/outputs/YYYYMMDD_HHMMSS/
```

可視化スクリプトは TSV ファイルと同じディレクトリに `generated_NNN.png` を出力する。  
詳細は `visualize/README.md` を参照。

## 開発環境

- OS: Linux
- Python: 3.12（システムインストール済み）
- 依存ライブラリ: venv で仮想環境を作成し pip でインストール
  - ライブラリのインストールコマンドは提示するが、実行は人手で行う
