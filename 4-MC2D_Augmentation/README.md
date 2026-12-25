# EXP-004 データ拡張の予備実験

[実験計画](../doc/データ拡張と入力表現.md)の第 0 段階を扱う。UA-DETRAC 全動画版と MOTSynth 全動画版で、単独拡張の改善幅を RGB と比較する。入力は RGB、Bayer1、Bayer3 の 3 形式。Gray1 の効果の方向は未検証で、探索・本学習の候補に残す。

## 追加 seed の再現性検証

1 データセットあたり、拡張なし・左右反転・平行移動・拡大縮小・明度・彩度・色相・回転・透視変換・Mosaic・MixUp の 11 条件を RGB・Bayer1・Bayer3 で比較する。seed 1 の 33 試行は従来の train_all.py を使う。追加分は seed 0 と 2 で各 33 試行、計 66 試行。合計 99 試行で Gray1 は含めない。

4090 側は EXP-006 を実行したリポジトリと仮想環境を使用する。配布 ZIP を使う場合は MC2D 直下に展開する。データは別途必要。MOTSynth は下記の手順で元動画と注釈から作成するか、5070 Ti 側の `4-MC2D_Augmentation/dataset/motsynth_full` をデータ用ディレクトリごと同じ配置にコピーする。旧実験の変換済み PNG だけでは過去の RGB を復元できない。UA-DETRAC を対象にする場合は `ua_detrac_full` を指定し、旧変換済みデータと UA 用 RGB キャッシュを用意する。

```bash
cd ~/MC2D
source wsl_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd 4-MC2D_Augmentation
# 予定のみ。データは不要
python scripts/repeat.py --dataset motsynth_full --seeds 0 2 --no-fill --dry-run
# データ・既存結果の確認のみ
python scripts/repeat.py --dataset motsynth_full --seeds 0 2 --no-fill --check
```

実行は seed ごとに分けられる。2 本を続けて実施する場合は `--seeds 0 2` とする。初回に seed ごとの Scratch 初期重みを `weights/initial/` に保存する。8 workers、batch 32。再実行時は完了分を照合し、中断分を再開する。

```bash
python scripts/repeat.py --dataset motsynth_full --seeds 0 --no-fill
python scripts/repeat.py --dataset motsynth_full --seeds 2 --no-fill
```

単独で実行する場合の例。

```bash
python scripts/repeat.py --dataset motsynth_full --seeds 0 --method mosaic --format bayer3 --no-fill
```

各 seed で同 GPU の拡張なしとの差を計算し、次に入力形式間の改善幅を比較する。追加分だけの集計と、2 台分の results と weights を同じディレクトリ構成に集めた後の集計を分ける。全試行の揃った seed を指定する。出力は `results/reports/<dataset>/seeds_<番号>/` の paired.csv と summary.csv。標本 SD は 2 seed 以上で計算する。

```bash
python scripts/report_repeats.py --dataset motsynth_full --seeds 0 2
python scripts/report_repeats.py --dataset motsynth_full --seeds 0 1 2
```

## UA-DETRAC を 5070 Ti で開始する

WSL の既存環境、`2-MC2D_Input` の変換済みデータ、seed 1 の共有初期重み・学習記録・先頭画像 ID、作成済みの連続 RGB キャッシュを使う。[速度検証](doc/loader.md)を踏まえ、拡張なし 3 回も同じ 8 ワーカーで学習する。

```bash
cd ~/MC2D
source wsl_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd 4-MC2D_Augmentation
python scripts/train_all.py --workers 8 --baseline train --no-fill
```

予定だけを見るには末尾に `--dry-run` を加える。中断時は同じコマンドで完了済みを検査してスキップし、未完了の試行を最後の保存 epoch から再開する。最初の保存前なら初期状態から開始する。通常の中断を想定しており、破損や設定変更があると停止する。重みとログはこのディレクトリの `weights/` と `results/` に分ける。

単独での実行例と集計は以下の通り。集計は拡張なしの 3 形式が揃ってから実行し、未完了の手法を保留する。

```bash
python scripts/train_trial.py --method mosaic --format bayer3 --workers 8 --no-fill --resume
python scripts/report.py --workers 8 --baseline train
```

## 比較条件

- YOLO26n、Scratch、既存 seed 1・追加 seed 0 と 2、672 × 384、batch 32、Δt=1、BF16、compile 無効。AdamW、初期 LR 0.001、cosine、warmup 3、最低 30・最大 300 epoch、patience 15。同一 seed の各条件で同一初期重みを読み、Ultralytics の学習ループと既存の共通評価器を使う。
- `none` の後、`flip translate scale value saturation hue rotate perspective mosaic mixup` の順に各 3 形式を別プロセスで学習する。複数手法の併用なし。反転 50%、Mosaic 50%、MixUp 10%。他は毎回抽選する。[設定値](scripts/plan.py)は最終 epoch まで固定。
- UA-DETRAC の教師時刻 t は各訓練動画の 3、5、7、… フレーム。訓練は 34,366 例、1,074 バッチ。MOTSynth は下記の 20 フレーム間隔を使う。Bayer3 は連続した t−2、t−1、t を使う。RGB と Bayer1 は t だけを読む。各素材にはリサイズ・上下余白付与済みの RGB を使う。拡張後に左上 R の RGGB を生成する。
- seed・epoch・画像 ID・手法で抽選を固定する。画像 ID は動画と教師時刻の組に対応する。時刻間と入力形式間で追加素材・配置・変換パラメータを共有する。検証と固定訓練プローブは既存の入力をそのまま使う。test は使用しない。
- Mosaic は異なる 4 例を縦横 35〜65% の位置で区切り、各領域を覆うよう等方拡大縮小・中央切り出しする。MixUp は異なる 2 例を Beta(32,32) で混ぜて両方の枠を残す。正例は変形後の外接矩形の 10% 未満しか残らない場合に除外する。crowd は正例に含めず、共通 COCO 評価では従来の無視領域を用いる。
- `results.csv` と `history.json` に適用率、実読込フレーム数、枠の残存数と削除数、MixUp の平均係数、平均絶対画素変化量、待ち時間、サンプル順の照合結果と既存の評価・勾配指標を記録する。集計 CSV は `results/pilot_train_w8.csv`。最高 val mAP50–95 と epoch 6〜15 平均について、各形式の絶対値、拡張なしからの差、RGB との改善幅の差、Bayer3 と Bayer1 の差およびその変化をポイントで示す。1 seed のため手法選定の参考値とする。

## MOTSynth のデータ準備

元動画・注釈は `~/datasets/MC2D/dataset/MOTSynth`、拡張用データの保存先は `~/datasets/MC2D/4-MC2D_Augmentation/dataset/motsynth_full/672x384/stride20`。旧 EXP-002 の訓練 PNG を使わず、再生成できる。今回の移行では EXP-002 の検証・テスト PNG、COCO 注釈、照合用レコードをここに引き継いだ。EXP-002 自体を再学習する場合は従来の変換スクリプトで旧データの再生成が必要になる。

- 訓練 612 動画 × 90 例で 55,080 例（batch 32 で 1,722 バッチ）。検証とテストは各 76 動画、各 6,840 例。
- 教師時刻は 1 始まりで 3、23、43、…、1783。各時刻の t−2、t−1、t をこの順序で `train_rgb/<動画ID>.rgb` に連結する。1 動画 270 枚、計 165,240 枚（RGB uint8、672 × 384、約 119.1 GiB）。間の 17 枚は保存しない。
- RGB・Bayer1 は各組の末尾、Bayer3 は 3 枚すべてを読み、拡張後に各入力形式に変換する。固定訓練プローブは同じキャッシュから拡張なしで作る。検証では従来の PNG を読む。

以下は変換・検査・実行予定の確認のみ。キャッシュ作成は再実行時に動画ごとの記録とファイルを照合し、完了分を再利用する。元の EXP-002 の照合記録がある場合は同じ時刻の RGB・Bayer3 を全件比較できる。新規構築時の照合記録は同じ変換から生成される。

```bash
cd ~/MC2D
source wsl_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd 4-MC2D_Augmentation
python scripts/prepare_motsynth_cache.py --workers 10
python scripts/verify_motsynth_cache.py --workers 3
python scripts/verify_inputs.py --dataset motsynth_full
python scripts/train_all.py --dataset motsynth_full --workers 8 --baseline train --no-fill --dry-run
```

従来の seed 1 の予備実験には EXP-002 の MOTSynth 用 YOLO26n seed 1 の初期重みと実験記録を使う。`--dataset motsynth_full` は単独実行・一括実行・速度計測・集計で共通。省略時は UA-DETRAC。結果は `exp004_mot_*`、集計は `results/pilot_mot_train_w8.csv` に分ける。

## UA-DETRAC のキャッシュの再生成と動作確認

キャッシュは訓練 50 動画の必要範囲 68,782 枚を動画単位で格納する。保存先は `~/datasets/MC2D/4-MC2D_Augmentation/dataset/ua_train_rgb`、容量は約 49.6 GiB。削除後に再生成する場合だけ、元の UA-DETRAC ZIP を使って 1 行目を実行する。2 行目は全ファイルのハッシュ検査。3 行目は各動画の最初と最後の教師時刻と、10 手法それぞれ 8 例を調べる。最終行は訓練・検証各 4 例の動作確認で、出力先は `.runtime/check/w8` に限定する。

```bash
python scripts/prepare_cache.py --workers 6
python scripts/prepare_cache.py --verify --workers 6
python scripts/verify_inputs.py
python -m unittest discover -s tests
python scripts/train_trial.py --method mixup --format bayer3 --workers 8 --smoke --no-fill
```
