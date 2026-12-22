# UA-DETRAC の変換

[公式配布ページ](https://sites.google.com/view/daweidu/projects/ua-detrac) の画像と正解ラベルを WSL2 で使用する。原本は下記の 5 ファイル。DETRAC-Images.zip は全 100 動画を含む。変換時に対象の JPEG を直接読むので、展開済みフォルダや既存検出器の予測、MATLAB のツールキットは不要。

```text
~/datasets/MC2D/dataset/UA-DETRAC/
├── DETRAC-Images.zip
├── DETRAC-Train-Annotations-XML.zip
├── DETRAC-Train-Annotations-MAT.zip
├── DETRAC-Test-Annotations-XML.zip
└── DETRAC-Test-Annotations-MAT.zip
```

## 実行

```bash
cd ~/MC2D
source wsl_env.sh
cd 2-MC2D_Input
python scripts/prepare_dataset.py --dataset ua_detrac --size 384 --workers 4
python scripts/verify_dataset.py --dataset ua_detrac --size 384 --workers 4
```

- 原本と対応関係だけの確認には作成時に `--dry-run` を付ける。[SHA-256](checksums.sha256) と全選定動画の XML・MAT の対応を照合する。
- `--size 512` は別出力。形式を絞る場合は両コマンドで同じ `--format` を指定する。検査時の `--deep` は全画素と教師を原本から再計算する。
- 少量テストは両コマンドに `--sample 3` を付ける。各動画の 3〜5 枚目が教師時刻になり、結果は `sample_3/` 以下に隔離される。
- 標準出力先は `~/datasets/MC2D/2-MC2D_Input/dataset/ua_detrac/384/dt1/`。途中で止めた場合は同じコマンドを再実行する。完了済み動画では保存済みのハッシュを検証する。
- 今回追加した入口はデータ変換・検査用。実験の学習キューおよび既存の学習条件は変更していない。

## 分割と数え方

[split.json](split.json) で分割と動画順を固定し、[sequences.csv](sequences.csv) に選定時の動画統計を保存する。学習・検証には公式 Train、最終評価には公式 Test のみを使用。各動画の全フレームを連続して読み、最初の 2 枚を履歴に用いる。全形式とも 3 枚目以降を教師時刻とする。正例のない画像も残す。時刻は動画内で `frame_n` が 1 始まり、`t` が 0 始まり。

| 分割 | 動画 | 教師時刻 | car | bus | van | others | 正例計 | 正例なし画像 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 16 | 23,032 | 137,585 | 7,570 | 17,194 | 1,473 | 163,822 | 500 |
| val | 4 | 6,642 | 25,796 | 6,508 | 1,975 | 513 | 34,792 | 41 |
| test | 4 | 5,397 | 37,027 | 4,458 | 2,157 | 2,471 | 46,113 | 8 |

車種の出現、物体サイズ、動き、無視領域の割合、天候、カメラ状態を見て選定した。似た画角は代表フレームで照合して分割間の重複を避けたが、撮影地点 ID がないため別地点であることまでは保証できない。検証に sunny は含まれない。テストは晴天・曇天・夜間・雨天を各 1 本。精度はこの部分集合での値として扱う。

## 教師と無視領域

1. 公式ツールキットの `utils/parseGT.m` の定義に従い、無視領域を考慮済みの配布 MAT にある有効枠を採用する。X は中心、Y は下端。MAT の座標原点は 1 なので、左上を `(X − W/2 − 1, Y − H − 1)` に変換する。
2. MAT の列番号は追跡 ID と一致するとは限らない。フレーム番号と丸めた左上・幅・高さを照合し、XML から車種と追跡 ID を取得する。対応が一意でない場合はエラーで停止する。5 枠の不一致がある MVI_20064 は選定外。
3. COCO のカテゴリ ID は car=1、bus=2、van=3、others=4。YOLO TXT は順に 0〜3。全形式で現在フレームの教師を使う。MAT に正例がなければ XML のフレーム記載がなくても有効。
4. XML の無視矩形はカテゴリ別の COCO 評価用に 4 カテゴリ各 1 件の `iscrowd=1` として保持する。`crowd` の件数は実際の車両数に含めない。対象画素は塗りつぶさず、YOLO TXT に無視矩形は書かない。現行の検出損失では無視領域内の負例損失まではマスクしない。公式の追跡評価と同一の評価規則ではない。
