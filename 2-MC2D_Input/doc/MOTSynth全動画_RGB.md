# MOTSynth 全動画の入力変換と RGB 比較

YOLO26n・s・m を同じフレームでスクラッチ学習する。縮小済みの 512×288 JPEG は使わず、1920×1080 の MP4 から直接 672×378 に縮小し、上下に 3 px ずつ値 114 の余白を入れる。入力の幅は 672、高さは 384。物体枠は原画内にクリップし、縦横とも 0.35 倍して y 座標に 3 px を加える。人物の crowd 領域は COCO 評価用に保存し、学習の正例からは外す。

## データ

原本は WSL の `~/datasets/MC2D/dataset/MOTSynth` にある `video/div{1,2,3}/*.mp4` および `MOTSynth_coco_annotations/annotations/*.json`。変換先は `~/datasets/MC2D/2-MC2D_Input/dataset/motsynth_full/672x384/stride20`。

動画 ID は 000〜767 のうち 524、629、652、757 を除く 764 本。分割は `metadata/motsynth_full/split.json` で固定する。ID の 128 のビットだけが異なる動画は同一分割にまとめる。各動画の 1 始まりの frame_n を 3, 23, …, 1783 とし、各 90 枚を使う。RGB、Gray1、Bayer1 は現在フレームのみを使い、Bayer3 は直前 2 枚と現在フレームを時刻順に重ねる。

| 用途 | 動画数 | 画像数 |
|---|---:|---:|
| 訓練 | 612 | 55,080 |
| 検証 | 76 | 6,840 |
| テスト | 76 | 6,840 |

テストは変換と整合性検証まで。重みの選択には共通 COCO 評価の検証 mAP50–95（全サイズで EMA）を用いる。

## 現行の 4 形式を変換・検査する

```bash
cd ~/MC2D/2-MC2D_Input
source ../wsl_env.sh
python -u scripts/prepare_motsynth_full.py --workers 4 &&
python -u scripts/prepare_motsynth_full.py --workers 4 --verify
```

この手順では学習は起動しない。中断時は同じコマンドを再実行する。全 764 本が揃い、検証ログ末尾に `Verified` と 4 形式が表示されたことを確認する。外付けの原本を直接使う場合は両コマンドに `--source /mnt/e/Storage/motsynth` を追加する。検査内容と追加の全画素照合については[データセット作成](データセット作成.md)を参照。

## RGB のみの変換と学習を連続実行する場合

```bash
cd ~/MC2D/2-MC2D_Input
bash scripts/run_motsynth_full.sh
```

モデルを絞る場合は `bash scripts/run_motsynth_full.sh yolo26s yolo26m` のように指定する。既定では変換済み動画を再利用し、PNG と COCO 注釈を検証した後、YOLO26n、s、m の順に学習する。キューの二重起動を防ぐため、実行中の再起動は拒否する。学習中断後に同じ条件で再実行すると完了したモデルを飛ばし、中断したモデルを最後の保存エポックから再開する。このシェルスクリプトは変換と検査に `--rgb-only` を指定する。

```bash
cd ~/MC2D/2-MC2D_Input
cat .runtime/full_pipeline.status
tail -n 4 .runtime/full_prepare.log
tail -F .runtime/full_pipeline.log
```

変換検証の詳細は `.runtime/full_verify.log`。ログと重みはそれぞれ `results/` と `weights/` の `native_motsynth_full_<model>_672x384_stride20_dt1_scratch_seed0_rgb_bs32/` 配下に保存する。

## 検証済みデータでモデルごとに実行する場合

キューが動いていないときに実行する。全サイズとも seed 0、batch 32、30〜300 epoch、patience 15、AdamW、初期学習率 0.001、warmup 3 epoch、cosine、データ拡張なし。通常の埋め処理を維持する。

```bash
cd ~/MC2D/2-MC2D_Input
source ../wsl_env.sh
python scripts/train.py --dataset motsynth_full --size 672x384 --format rgb --model yolo26n --seed 0 --workers 6 --resume
python scripts/train.py --dataset motsynth_full --size 672x384 --format rgb --model yolo26s --seed 0 --workers 6 --resume
python scripts/train.py --dataset motsynth_full --size 672x384 --format rgb --model yolo26m --seed 0 --workers 6 --resume
```
