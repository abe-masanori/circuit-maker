# バリデーションモジュール

生成サーキットが `circuit_characteristic.md` の条件を満たすかチェックする共通ライブラリ。  
各アルゴリズムのスクリプトからインポートして使用する。

## 提供する関数

### `load_circuit(filepath)`
tsv ファイル（`train_data_prep/` または生成済みファイル）を読み込む。

```python
x, z, curvature = load_circuit("outputs/20240101_120000/generated_001.tsv")
```

### `validate(x, z, curvature)`
1サーキット分のデータを検証し、結果を辞書で返す。

```python
result = validate(x, z, curvature)
print(result["pass"])   # True / False
print(result["note"])   # 不合格理由（合格時は空文字）
```

戻り値のキー:

| キー | 型 | 内容 |
|------|----|------|
| `n_points` | int | 点数 |
| `length_m` | float | 全長（m） |
| `n_corners` | int | コーナー数 |
| `min_radius_m` | float | 最小コーナー半径（m） |
| `max_straight_m` | float | 最長ストレート（m） |
| `aspect_ratio` | float | バウンディングボックスの縦横比 |
| `is_closed` | bool | 閉ループか |
| `has_intersection` | bool | 自己交差ありか |
| `pass` | bool | 全条件合格か |
| `note` | str | 不合格理由（合格時は空） |

### `build_index(run_dir)`
実行ディレクトリ内の全 `generated_*.tsv` を一括検証し `index.tsv` を生成する。

```python
build_index("my_algorithm/outputs/20240101_120000")
```

## 各アルゴリズムからの使い方

```python
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[1]))  # プロジェクトルートを追加

from validate.validate import validate, build_index

# 生成ループ
run_dir = Path("my_algorithm/outputs/20240101_120000")
run_dir.mkdir(parents=True, exist_ok=True)

for i, (x, z, curvature) in enumerate(generate(n=100), start=1):
    out_path = run_dir / f"generated_{i:03d}.tsv"
    pd.DataFrame({"x": x, "z": z, "curvature": curvature}).to_csv(
        out_path, sep="\t", index=False, float_format="%.4f"
    )

# まとめてバリデーション
build_index(run_dir)
```

## チェック項目と判定基準

| チェック項目 | 判定基準 |
|------------|---------|
| 全長 | 3,500m 以上 7,000m 以下 |
| コーナー数 | 12 以上 23 以下 |
| 最小コーナー半径 | ≥ 8m |
| ヘアピン | R ≤ 25m のコーナーが 1 か所以上 |
| 最長ストレート | 600m 以上 1,500m 以下 |
| 閉ループ | 終点と先頭の距離 < 2.0m |
| 自己交差 | 1 か所以内 |
| アスペクト比 | ≤ 4.0 |
| 回転方向 | 時計回りまたは反時計回りに統一 |

## 注意

- 点間隔が 1m/点（`train_data_prep` と同じ）であることを前提とする
- 自己交差チェックは O(N²) のため、長いサーキット（N > 5,000）では数秒かかる場合がある
