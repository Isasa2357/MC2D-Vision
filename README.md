# MC2D-Vision

**Multi-Channel 2D Representations for Spatiotemporal Visual Recognition**

Bayer 画像を Vision NN に直接入力したときの認識性能と、過去フレームをチャンネル方向に重ねたときの効果を調べる研究プロジェクトです。MC2D は、複数の画像平面をチャンネル方向に重ね、1 枚の 2 次元画像としてモデルに入力する表現です。

## 研究テーマと実験の対応

| フォルダ | 内容 |
|---|---|
| [1-MC2D_Yolo](1-MC2D_Yolo/doc/実験計画書.md) | Ego3DHands と YOLO26n-Pose による基礎実験。既存の学習・再開手順と保存先を維持 |
| [2-MC2D_Input](2-MC2D_Input/) | 入力表現の効果を検証する共通の実験用フォルダ。学習スクリプト・データ・重み・ログを 2 課題で共用 |

- [EXP-001　Bayer 直接入力の効果](2-MC2D_Input/analysis/EXP-001_Bayer/) では、単時刻の RGB、Gray、Bayer を比較します。
- [EXP-002　時間情報の追加効果](2-MC2D_Input/analysis/EXP-002_Temporal/) では、現在の Bayer 画像に過去 2 枚を加えたときの検出精度の変化を調べます。

旧計画の EXP-001 は `1-MC2D_Yolo` の基礎実験を指します。新しい 2 課題の [共通実験条件](2-MC2D_Input/doc/共通実験条件.md) と [スクリプトの配置](2-MC2D_Input/scripts/) は `2-MC2D_Input` にまとめました。キャッシュの導入や Bayer 向けモデル構造の検討は [今後の研究テーマ](doc/今後の実験候補.md) として分けます。

## 基礎実験　Ego3DHands による手の姿勢推定

以下のデータ準備と学習手順は `1-MC2D_Yolo` 用です。

[実験計画書](1-MC2D_Yolo/doc/実験計画書.md) · [全 54 回の個別コマンド](1-MC2D_Yolo/doc/学習コマンド.md) · [データ確認結果](1-MC2D_Yolo/doc/Ego3DHands_データ確認.md)

Ego3DHands Dynamic の画像を 512 × 512 × 3 に変換し、YOLO26n-Pose で時刻 `t` の手を検出して片手あたり 21 関節を推定します。Gray は輝度画像、Bayer は RGB 画像から生成した疑似 RGGB モザイクです。

| 入力 | 1 面目 | 2 面目 | 3 面目 | 間隔 Δt |
|---|---|---|---|---|
| `rgb` | R(t) | G(t) | B(t) | — |
| `gray1` | Gray(t) | Gray(t) | Gray(t) | — |
| `bayer1` | Bayer(t) | Bayer(t) | Bayer(t) | — |
| `gray3` | Gray(t−2Δt) | Gray(t−Δt) | Gray(t) | 1・2・4 |
| `bayer3` | Bayer(t−2Δt) | Bayer(t−Δt) | Bayer(t) | 1・2・4 |

例えば Δt = 4 でフレーム 100 の姿勢を推定するときは、92、96、100 の 3 枚を使います。次の推定には 93、97、101 を使うため、推定対象は毎フレーム進みます。

**9 入力条件 × 2 初期化方式 × 3 seed = 54 回**を計画しています。COCO 事前学習済み重みから始める Pretrained と、モデル定義から全層を初期化する Scratch を比較します。主指標は同じ初期化方式・間隔・seed での `bayer3 − gray3` の Pose mAP50–95 差です。

## 1. 環境を構築する

WSL2 の Ubuntu 22.04 で、Linux 版の Git、[uv](https://docs.astral.sh/uv/)、g++、OpenCV 用の共有ライブラリを使います。必要に応じて `sudo apt update` と `sudo apt install git g++ libgl1 libglib2.0-0` を実行し、`nvidia-smi` で GPU を確認してください。

新しい端末では GitHub にアクセスできる状態で、WSL のホームディレクトリに clone します。以降の手順はすべて `~/MC2D` から実行します。

```bash
git clone https://github.com/Isasa2357/MC2D-Vision.git ~/MC2D
cd ~/MC2D
uv run setup_env.py
uv run --locked python -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
```

[setup_env.py](setup_env.py) は Python 3.12 の仮想環境を `.venv/` に作成し、[uv-torch-setup](https://github.com/Isasa2357/uv-torch-setup) で PyTorch と torchvision の配布元を選びます。初回と環境更新には同じコマンドを使います。CUDA 環境ではセットアップ中にコンパイルの動作も確認します。

## 2. 原本を配置する

[Ego3DHands Dynamic](https://github.com/AlextheEngineer/Ego3DHands#ego3dhands-static--dynamic) の展開済みの `train/` と `test/` を次の位置に置きます。原本・変換済み画像・学習済み重みはリポジトリに含まれません。

```text
~/datasets/MC2D/
├── dataset/Ego3DHands_dynamic/
│   ├── train/seq_00000/00000/color_new.png
│   └── test/seq_00000/00000/color_new.png
└── 1-MC2D_Yolo/dataset/        # 変換スクリプトが生成
```

各フレームの画像、`location_2d.npy`、`gt_seg.png` を使います。パスの設定は [dataset.yaml](1-MC2D_Yolo/config/dataset.yaml)、学習 90 動画・検証 10 動画・公式テスト 10 動画の割り当ては [split.json](1-MC2D_Yolo/metadata/split.json) を参照してください。

## 3. 一つの条件で動作を確認する

小規模な `smoke` で、RGB の生成、SHA-256 検査、Scratch 学習、検証データでの評価までを確認できます。実行予定だけを確認する場合は各コマンドの末尾に `--dry-run` を付けます。

```bash
uv run --locked python 1-MC2D_Yolo/scripts/prepare_dataset.py --stage smoke --format rgb
uv run --locked python 1-MC2D_Yolo/scripts/verify_dataset.py --stage smoke --format rgb
uv run --locked python 1-MC2D_Yolo/scripts/train.py --stage smoke --format rgb --init scratch --seed 0
uv run --locked python 1-MC2D_Yolo/scripts/evaluate.py --stage smoke --format rgb --init scratch --seed 0
```

原本を用意する前でも、一時データを使った CPU テストを実行できます。

```bash
uv run --locked python -m unittest discover -s 1-MC2D_Yolo/tests -v
```

## 4. 本実験を 1 条件ずつ実行する

初期化方式と seed が違っても、入力形式と間隔が同じなら変換データを共用できます。ここでは **3 Bayer、Δt = 4、Scratch、seed 0** を例にします。ほかの組み合わせは [全 54 回の個別コマンド](1-MC2D_Yolo/doc/学習コマンド.md) から選べます。

### データを生成・検査する

```bash
uv run --locked python 1-MC2D_Yolo/scripts/prepare_dataset.py --stage main --format bayer3 --dt 4 --workers 8
uv run --locked python 1-MC2D_Yolo/scripts/verify_dataset.py --stage main --format bayer3 --dt 4
```

- `--format all` は、Δt = 1 では 5 形式、Δt = 2、4 では `gray3` と `bayer3` を生成・検査します。
- 同じ実験の生成コマンドは一度に 1 つ実行します。`--workers` で動画単位の並列数を指定できます。
- 中断後は同じ条件で再実行できます。生成条件と検査値が一致する動画は再利用し、再生成結果が記録済みの SHA-256 と異なる場合は停止します。

### 学習する

```bash
uv run --locked python 1-MC2D_Yolo/scripts/train.py --stage main --format bayer3 --dt 4 --init scratch --seed 0
```

| 項目 | 本実験の設定 |
|---|---|
| 初期化 | `--init pretrained`（既定）または `--init scratch` |
| 間隔・seed | `--dt 1`（既定）・`2`・`4`、`--seed 0`・`1`・`2` |
| 学習 | batch 64、workers 8、AMP 有効、`compile=False`、CUDA Graph 無効 |
| 停止条件 | 最小 30、最大 300 epoch。検証 Pose mAP50–95 が 30 epoch 連続で最高値を更新しなければ停止 |
| 採用重み | 検証 Pose mAP50–95 が最高の `best_pose.pt`。同点なら最初の epoch |

中断した学習を再開する場合に限り、同じコマンドに `--resume` を付けます。対応する `last.pt` と実行記録を使用します。

### 評価する

```bash
uv run --locked python 1-MC2D_Yolo/scripts/evaluate.py --stage main --format bayer3 --dt 4 --init scratch --seed 0
```

`--stage main` は検証用です。公式テストは条件と採用重みを確定してから、生成・検査・評価の各段階に `--stage test` を指定します。全条件で t = 8～499 の最大 4,920 件を使います。`evaluate.py` の集計対象は Ultralytics 標準の検出・姿勢指標です。PCK、移動量別集計、速度計測は別途行います。

## 5. 別の端末で再現する

| 保存場所 | 内容 | 管理方法 |
|---|---|---|
| [common/](common/)、[scripts/](1-MC2D_Yolo/scripts/)、[config/](1-MC2D_Yolo/config/) | 共通変換・実験用コード・設定 | Git |
| [metadata/](1-MC2D_Yolo/metadata/) | 動画分割、生成条件、動画別の検査値 | 間隔ごとに `manifest*.json` と `checksums*.json` を対で共有 |
| `~/datasets/MC2D/dataset/` | 原本 | 端末に別途配置して保管 |
| `~/datasets/MC2D/1-MC2D_Yolo/dataset/` | 派生画像・ラベル・データ定義 | 端末ごとに生成。実験後に再生成可能 |
| `1-MC2D_Yolo/weights/` と `1-MC2D_Yolo/results/` | 重み・実行記録・入力例・評価結果 | Git 管理外。同じ時点の組をバックアップ |

- パッケージ変更時は `uv add` または `uv remove` を使い、`pyproject.toml` と `uv.lock` を一緒に共有します。変更を受け取った端末では `uv run setup_env.py` を再実行します。バックエンドが異なる場合は両ファイルが更新されることがあります。
- 依存パッケージ全体の更新は `uv run setup_env.py --upgrade`、CPU 版の選択は `uv run setup_env.py --torch-backend cpu` です。引数なしで再実行すると自動選択に戻ります。
- ホームディレクトリのパスが変わったら、対象条件の `prepare_dataset.py` を再実行してデータ定義を更新します。新しい間隔を最初に生成した端末から検査値を共有すると、別の端末で生成した結果を照合できます。

## 研究ノート

- [RGB の予備実験](1-MC2D_Yolo/doc/RGB予備実験.md) · [学習ログと重みの保存仕様](1-MC2D_Yolo/doc/実験計画書.md#81-学習時の自動保存)
- [GPU 学習時間の調査](1-MC2D_Yolo/doc/GPU学習時間調査.md) · [VRAM 使用量の調査](1-MC2D_Yolo/doc/VRAM使用量調査.md)
- [WSL2 のコンパイルモード比較](1-MC2D_Yolo/doc/WSL2コンパイル比較.md) · [CUDA Graph の比較](1-MC2D_Yolo/doc/CUDA_Graph比較.md)
