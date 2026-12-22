# UA-DETRAC 全動画の RGB 検証

UA-DETRAC の全 100 動画で、異なる撮影動画に対する検出性能を調べる。MOTSynth 全動画版の総画像数 68,760 枚に近づけるため、UA-DETRAC の教師時刻は 2 フレーム間隔とした。入力サイズと画像処理は両データセットでそろえる。

| 分割 | UA-DETRAC 動画数 | UA-DETRAC 画像数 | MOTSynth 画像数 |
|---|---:|---:|---:|
| 訓練 | 50 | 34,366 | 55,080 |
| 検証 | 10 | 7,482 | 6,840 |
| テスト | 40 | 28,136 | 6,840 |
| 合計 | 100 | 69,984 | 68,760 |

総数の差は 1,224 枚（約 1.78%）。batch 32 での 1 epoch の更新回数は UA-DETRAC が 1,074 回、MOTSynth が 1,722 回となる。同じ epoch 数でも訓練に使う画像数は異なる。

## 分割と画像処理

- [動画の分割](../metadata/ua_detrac_full/split.json)と[原本フレーム数](../metadata/ua_detrac_full/frames.json)を固定。公式 Train の 60 本を訓練・検証に分割し、公式 Test の 40 本をテスト用に確保した。旧 24 本の所属は維持した。検証用に晴天の動画も加え、類似した画角の MVI_40732 と MVI_40751 をともに検証に含めた。動画単位で分離しているが全撮影地点の独立性は未確認。
- 1 始まりのフレーム番号 3, 5, 7, … を採用。RGB 画像には現在時刻のみを使用。将来 MC2D を作る場合は原本から連続 3 フレームを取得する。例えば教師 5 に対する入力は 3, 4, 5。教師の間引きと Δt=1 は独立している。
- 原本 960×540 JPEG を 672×378 に縦横とも 0.7 倍し、上下各 3 px を値 114 で埋めて 672×384 PNG にする。車両枠は画像内にクリップして同じ倍率で変換し、縦方向に 3 px 加算する。
- [従来版のラベル規則](../metadata/ua_detrac/README.md)を継承。car、bus、van、others の 4 クラス。学習と評価には COCO JSON を使う。無視領域は評価で iscrowd として処理し、学習時の負例損失にはマスクをかけない。
- MVI_20064 の 320〜324 枚目は XML の追跡 ID 27 と MAT の矩形が一致しない。319、325 枚目の両方で同一の MAT 列が XML の ID 27、car と一致することを確認し、当該列の MAT 矩形を採用する。今回の対象は 321、323 枚目の各 1 枠。条件を満たさない場合は変換を中止する。

## 変換と全件照合

```bash
cd ~/MC2D/2-MC2D_Input
source ../wsl_env.sh
python scripts/prepare_ua_detrac_full.py --workers 4
python scripts/prepare_ua_detrac_full.py --verify --workers 4
```

入力は `~/datasets/MC2D/dataset/UA-DETRAC/` の 5 個の ZIP。出力は `~/datasets/MC2D/2-MC2D_Input/dataset/ua_detrac_full/672x384/stride2/`。検査時は原本の SHA-256、原本から再計算した画像と注釈、PNG のハッシュ、COCO JSON と manifest を照合する。

## 変換結果と動作確認

全 69,984 枚を原本と照合済み。全分割でフレーム番号、画像 ID、矩形の範囲を検査し、分割をまたいで SHA-256 が一致する PNG は 0 件だった。

| 分割 | car | bus | van | others | 正例合計 | 正例のない画像 |
|---|---:|---:|---:|---:|---:|---:|
| 訓練 | 207,642 | 11,168 | 24,158 | 1,248 | 244,216 | 884 |
| 検証 | 35,862 | 5,234 | 3,174 | 528 | 44,798 | 20 |
| テスト | 257,316 | 32,685 | 17,777 | 8,110 | 315,888 | 125 |

全サイズとも通常の学習は batch 32 とする。[短い動作確認](学習手順.md#短い動作確認)は別の保存先で実施する。

## 本学習を個別に開始する場合

```bash
python scripts/train.py --dataset ua_detrac_full --size 672x384 --format rgb --model yolo26n --seed 0 --workers 6 --resume
python scripts/train.py --dataset ua_detrac_full --size 672x384 --format rgb --model yolo26s --seed 0 --workers 6 --resume
python scripts/train.py --dataset ua_detrac_full --size 672x384 --format rgb --model yolo26m --seed 0 --workers 6 --resume
```

[学習手順](学習手順.md)の公式 Trainer を使う。出力先は `results/` と `weights/` の `native_ua_detrac_full_<model>_672x384_stride2_dt1_scratch_seed0_rgb_bs32/`。旧版の結果は別に保管する。

標準設定は scratch、batch 32、30〜300 epoch、patience 15、データ拡張なし。訓練と検証の結果を確認するまではテスト精度を測定しない。
