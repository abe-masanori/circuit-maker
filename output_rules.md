# 生成データ出力ルール

## 座標ファイル（1サーキット = 1ファイル）

**形式**: タブ区切りCSV、ヘッダーあり

| カラム | 単位 | 内容 |
|--------|------|------|
| `x` | m | 東西座標（東が正） |
| `z` | m | 南北座標（南が正） |
| `curvature` | 1/m | 曲率（正=左旋回、負=右旋回） |

- 点間隔: **1.0 m/点**（train_data_prep と統一）
- 座標原点: 重心を原点に中心化
- 閉ループの表現: **末尾点 ≠ 先頭点**（周期列として暗黙的に閉じている）

---

## ディレクトリ構造

生成を1回実行するごとに、タイムスタンプ名のサブディレクトリを作成する。  
1回の実行で指定した数のサーキットを生成し、連番ファイルとして保存する。

```
<algorithm_name>/
├── outputs/
│   ├── 20240101_120000/        ← 1回目の実行（YYYYMMDD_HHMMSS）
│   │   ├── generated_001.tsv
│   │   ├── generated_002.tsv
│   │   ├── ...
│   │   └── index.tsv           ← この実行のサマリー
│   ├── 20240101_153000/        ← 2回目の実行
│   │   ├── generated_001.tsv
│   │   ├── ...
│   │   └── index.tsv
│   └── ...
├── <実装コード>
└── README.md
```

---

## ファイル命名規則

| ファイル | 命名規則 | 例 |
|---------|---------|-----|
| 実行ディレクトリ | `YYYYMMDD_HHMMSS` | `20240101_120000/` |
| 座標ファイル | `generated_NNN.tsv`（3桁連番） | `generated_001.tsv` |
| サマリー | 固定名 | `index.tsv` |

---

## index.tsv（実行ごとのサマリー）

タブ区切り、ヘッダーあり。1行 = 1サーキット。

| カラム | 内容 |
|--------|------|
| `file` | ファイル名（例: `generated_001.tsv`） |
| `generated_at` | 生成日時（ISO 8601: `2024-01-01T12:00:00`） |
| `n_points` | 点数 |
| `length_m` | 全長（m） |
| `n_corners` | コーナー数 |
| `min_radius_m` | 最小コーナー半径（m） |
| `max_straight_m` | 最長ストレート（m） |
| `aspect_ratio` | バウンディングボックスの縦横比（長辺/短辺） |
| `is_closed` | 閉ループか（True/False） |
| `has_intersection` | 自己交差ありか（True/False） |
| `pass` | 全条件を満たすか（True/False） |
| `note` | 不合格の理由（合格時は空） |

---

## バリデーション

`validate/validate.py` に共通バリデーション関数を実装する。  
各アルゴリズムはこのモジュールをインポートして index.tsv を生成する。

### validate.py が提供する関数

```python
load_circuit(filepath) -> (x, z, curvature)
    # tsv ファイルから x, z, curvature を読み込む

validate(x, z, curvature) -> dict
    # circuit_characteristic.md の全条件をチェックし結果を返す
    # 戻り値のキー: n_points, length_m, n_corners, min_radius_m,
    #               max_straight_m, aspect_ratio, is_closed,
    #               has_intersection, pass, note

build_index(run_dir) -> None
    # run_dir 内の全 tsv を検証し index.tsv を生成・上書きする
```

### チェック項目と判定基準

`circuit_characteristic.md` の条件に準拠する。

| チェック項目 | 判定基準 |
|------------|---------|
| 全長 | 3,500 m 以上 7,000 m 以下 |
| コーナー数 | 12 以上 23 以下 |
| 最小コーナー半径 | ≥ 8 m |
| ヘアピン | R ≤ 25 m のコーナーが 1 か所以上 |
| 最長ストレート | 600 m 以上 1,500 m 以下 |
| 閉ループ | 末尾と先頭の距離 < 2.0 m |
| 自己交差 | なし（または 1 か所以内） |
| アスペクト比 | ≤ 4.0 |
| 回転方向 | 全体として時計回りまたは反時計回りに統一 |

### ディレクトリ構造

```
validate/
├── validate.py
└── README.md
```

---

## 各アルゴリズムの実装での使い方（イメージ）

```python
import sys
sys.path.append(str(Path(__file__).parents[1]))  # プロジェクトルートを追加
from validate.validate import validate, build_index

# 生成ループ
for i, (x, z, curvature) in enumerate(generate(n=100), start=1):
    filepath = run_dir / f"generated_{i:03d}.tsv"
    save_circuit(filepath, x, z, curvature)

# 実行後にまとめてバリデーション・index.tsv 生成
build_index(run_dir)
```
