# 入力表現の比較に使うスクリプト

EXP-001 と EXP-002 の学習処理はこのディレクトリで共用する。[データセット作成と検査の手順](../doc/データセット作成.md)に従って入力を準備する。実行方法は[学習手順](../doc/学習手順.md)を参照。

| 配置 | 処理 |
|---|---|
| `prepare_dataset.py`、`verify_dataset.py` | 指定した入力条件の生成と照合 |
| `datasets/` | AnimalTrack と MOTSynth の動画・ラベル読込、共通形式への変換 |
| `train_all.py` | 対象条件を列挙し、未完了分を順番に実行・再開する |
| `runs.py` | 共通の学習設定、コマンド引数、実行状態、変換条件の照合 |
| `detection_data.py`、`metrics.py` | 検出用の画像・COCO 注釈の読み込みと共通評価 |
| `train.py` | データセット、モデル、入力形式、解像度、seed などを指定し、1 条件の学習または再開を行う |
| `models/` | YOLO26n と YOLOS-Tiny それぞれのモデル構築、学習・推論処理 |
| `evaluate.py` | 学習条件に対応する重みを読み、共通の評価対象で検出結果を集計する |

[AnimalTrack のラベル変換](datasets/animaltrack.py)は両モデルで共用する。GT 第 8 列の種別 ID を `to_model_id` で照合する。YOLO ラベルは両データセットで category_id − 1。YOLOS でも COCO の category_id を 0 始まりに変換し、評価時には元の ID に戻す。

実行を識別する情報にはデータセット、分割、モデル、初期化、解像度、入力形式、時間間隔、seed、学習設定を含める。研究課題の番号は保存先を分けるキーに含めない。例えば AnimalTrack、YOLO26n、384、1 Bayer、seed 0 の同一条件は EXP-001 と EXP-002 の双方から同じ `results/` と `weights/` を参照する。

Ego3DHands 用の実装と再開手順は [既存のスクリプト](../../1-MC2D_Yolo/scripts/) と [学習コマンド](../../1-MC2D_Yolo/doc/学習コマンド.md) を参照。
