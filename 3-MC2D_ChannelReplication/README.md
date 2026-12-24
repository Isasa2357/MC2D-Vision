# EXP-006 前半　1ch 入力と 3 面複製

[実験計画書](doc/実験計画書.md) · [全 18 試行の ID と倍率](doc/試行一覧.csv)

YOLO26s を用いる。UA-DETRAC は Bayer の A〜D と Gray の A・B、MOTSynth は Bayer の A〜C。各条件は seed 0・1。A の 6 試行を流用できれば、新規学習は UA-DETRAC 8 回、MOTSynth 4 回。RGB は別枠で参照する。

## 準備

既存の WSL 環境で、プロジェクトルートから開始する。以下はこのフォルダで実行するコマンド。各端末では既存の学習が終わってから GPU を使用する。

```bash
cd ~/MC2D
source wsl_env.sh
cd 3-MC2D_ChannelReplication
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

- [既存の全動画版](../2-MC2D_Input/doc/データセット作成.md)を読み取り専用で使う。既定は `~/datasets/MC2D/2-MC2D_Input/dataset`。変更時は各コマンドに `--data-root PATH` を付ける。画像の再変換は不要。
- 端末ごとに担当分の `2-MC2D_Input/weights/initial/native_*_yolo26s_*_seed*.pt` が必要。A と RGB の流用には同フォルダ配下の元実験の結果と重み一式が必要。別端末に移す場合も `2-MC2D_Input/results` と `2-MC2D_Input/weights` の構造を維持する。
- A・D は保存済みの 3 面を使い、B・C は全画像で複製の一致を確認して 1 面を使う。初段以外の重みは共通。初期値とサンプル順を検査し、各 epoch の画像 ID 列のハッシュを残す。
- [既存スクリプト](../2-MC2D_Input/scripts/)のサンプラー、評価器、記録処理、Ultralytics Trainer を読み込む。EXP-006 の出力はすべてこの実験用フォルダ内に保存する。

## 1. 既存結果と実行予定の確認

各端末で担当データセットを指定する。監査は CPU のみ。結果のハッシュ、初期重み、入力 manifest、試行設定、最良 epoch を確認する。未完了・欠損・不一致は理由を表示し、集計から除外して終了コード 1 を返す。`--seeds 0` で seed 0 に絞れる。

```bash
python scripts/report.py --dataset ua_detrac_full --references-only
python scripts/report.py --dataset motsynth_full --references-only
python scripts/train_all.py --dataset ua_detrac_full --no-fill --dry-run
python scripts/train_all.py --dataset motsynth_full --no-fill --dry-run
```

`--dry-run` はデータ読み込みや学習を行わず、予定と個別コマンドを出力する。学習時は監査で表示された元のメモリ初期化設定に合わせる。以下は `--no-fill` で学習した端末の例。元試行が `default fill` ならこのフラグを外す。

## 2. 補助診断（任意）　短時間の等価性試験

**今回は第 1 節の確認後、そのまま第 3 節の本学習に進める。** 1ch と 3 面複製の最終性能を比較する。診断での数値の一致は求めず、学習過程の差はログから別に解析する。

```bash
python scripts/probe.py --pair AA --optimizer AdamW --clip off --steps 1
python scripts/probe.py --pair AC --optimizer SGD --clip off --steps 1
python scripts/probe.py --pair DB --optimizer AdamW --clip single --steps 1 --dtype fp64
```

`AA` は同一処理の反復対照。左を複製版、右を 1ch 版として A 対 C、D 対 B を比較する。1 更新の確認後、次の組合せで各 100 更新を追跡する。各実行は初期重みから独立に開始する。

[実験計画書 第 7 節](doc/実験計画書.md) の 5 条件を D 対 B で実行する例。A 対 C は `--pair AC` に置き換える。反復対照には同じ設定の `--pair AA` を使う。

```bash
python scripts/probe.py --pair DB --optimizer SGD   --dtype fp64 --clip global --steps 100
python scripts/probe.py --pair DB --optimizer SGD   --dtype fp32 --clip global --steps 100
python scripts/probe.py --pair DB --optimizer AdamW --dtype fp32 --clip global --steps 100
python scripts/probe.py --pair DB --optimizer AdamW --dtype bf16 --clip global --steps 100
python scripts/probe.py --pair DB --optimizer AdamW --dtype bf16 --clip global --steps 100 --warmup
```

- 短時間試験は同じミニバッチを 2 モデルに与える。既定は batch 4、最大 32。メモリに応じて全条件を同じ `--batch` にそろえる。本学習は 32 固定。
- 既定は一定 LR、`--warmup` は本学習の最初の 3,222 更新の LR 補間を使う。初回は bias のみ非ゼロなので 2 更新以上を指定する。SGD は減衰・モメンタムなし。短時間試験には EMA を適用しない。
- `--clip off` は無効、`global` は全体 L2 ノルム 10、`single` は初段を 1 面分だけ数えて係数を求め、全パラメータに適用する対照。
- `--dtype bf16` は BF16 autocast、パラメータは FP32。CPU の BF16 試験では一部環境の逆伝播制限に対応するため、そのプロセス内で oneDNN を無効にする。FP64 は初段の重みを倍精度で合計する。既定の絶対・相対許容値は FP32 と BF16 で 1e-4・1e-3、FP64 で 1e-9・1e-7。`--atol` と `--rtol` で指定できる。超過は診断用の記録で、試験は継続する。
- `results/probes/<実行名>/steps.csv` に左右の測定値、相対 L2 誤差、コサイン類似度、符号反転、正例の一致率を記録する。分母が 0 の場合は空欄。`summary.json` で最初の許容値超過、正例変更の発生時点、全更新での一致率を確認する。完走前のフォルダには集計結果がないため、集計に使うときは `summary.json` の更新数も確認する。

## 3. 本学習

個別に実行する場合は CSV の trial_id を指定する。学習中の条件はロックされる。完了済みは検査してスキップする。

```bash
python scripts/train_trial.py --trial exp006_ua_yolo26s_bayer1_B_seed0 --resume --no-fill
python scripts/train_trial.py --trial exp006_ua_yolo26s_bayer1_C_seed0 --resume --no-fill
python scripts/train_trial.py --trial exp006_ua_yolo26s_bayer1_D_seed0 --resume --no-fill
python scripts/train_trial.py --trial exp006_ua_yolo26s_gray1_B_seed0 --resume --no-fill
python scripts/train_trial.py --trial exp006_mot_yolo26s_bayer1_B_seed0 --resume --no-fill
python scripts/train_trial.py --trial exp006_mot_yolo26s_bayer1_C_seed0 --resume --no-fill
```

一括実行は各端末で担当する行だけを実行する。A を除き CSV 順に 1 試行ずつ実行し、異常時は停止する。再実行時に中断した試行は再開する。Ultralytics 標準の再開は保存した EMA に基づくため、中断なしと完全に同じ軌跡になる保証はない。比較時には再開の有無を確認する。

```bash
# UA-DETRAC / RTX 5070 Ti
python scripts/train_all.py --dataset ua_detrac_full --no-fill
# MOTSynth / RTX 4090
python scripts/train_all.py --dataset motsynth_full --no-fill
```

A の ID を個別指定した場合は既存結果を監査する。再学習が必要なときだけ `--rerun-a` を追加する。再学習は EXP-006 側に保存し、以降の集計では専用の A を優先する。途中で失敗した A を旧結果に自動で差し替えることはない。

## 4. 評価と集計

val は暫定比較に使う。最終性能は val の共通 COCO 指標で選んだ最良 EMA 重みの test Box mAP50–95 で判断する。最良重みで予測を再出力する例と、データセット別の集計は以下のとおり。

```bash
python scripts/evaluate_trial.py --trial exp006_ua_yolo26s_bayer1_B_seed0 --split val
python scripts/report.py --dataset ua_detrac_full
python scripts/report.py --dataset motsynth_full
```

条件確定後に限り、各試行と同じ seed の RGB を test で評価する。次の例は UA-DETRAC 全試行を評価する。MOTSynth では `ds=motsynth_full` に変更する。

```bash
ds=ua_detrac_full
(
  set -e
  while IFS=, read -r id dataset model fmt seed condition rest; do
    if [ "$dataset" = "$ds" ]; then
      python scripts/evaluate_trial.py --trial "$id" --split test </dev/null
      if [ "$fmt" = bayer1 ] && [ "$condition" = A ]; then
        python scripts/evaluate_trial.py --trial "$id" --reference rgb --split test </dev/null
      fi
    fi
  done < doc/試行一覧.csv
  python scripts/report.py --dataset "$ds" --split test
)
```

- `results/<ID>/updates/epoch_NNN.csv` に本学習の更新ごとの画像 ID、損失、LR、勾配、クリップ係数と実効カーネルの変化を保存する。検証時に epoch 単位で書き出す。
- `results/<ID>/` にログ、`weights/<ID>/` に最良・最終重みと再開用の native チェックポイントを保存する。
- `results/evaluation/<run>/<split>/` に予測と再評価結果を保存する。元の A・RGB の評価結果もここに保存する。
- `results/reports/<dataset>/<split>/seeds_01/` の `scores.csv` に試行別の値と欠損理由、`paired.csv` に同一 seed の差・平均差・標本標準偏差・平均絶対差・最大絶対差（pt）、`audit.json` に照合情報を保存する。mAP の生値は 0〜1。2 seed で再現性や等価性を断定しない。

- val 集計の `learning_curves.csv` に同じ seed・epoch・更新数での条件間の差を保存する。差の向きは `contrast` の左辺 − 右辺。旧試行にない値は空欄にする。過程が異なっても、最終性能が概ね同じなら実用上同程度と扱う。

## CPU での動作確認

```bash
python -m unittest discover -s tests -v
python scripts/train_trial.py --trial exp006_ua_yolo26s_bayer1_C_seed0 --smoke --device cpu --workers 0
python scripts/evaluate_trial.py --trial exp006_ua_yolo26s_bayer1_C_seed0 --smoke --device cpu --workers 0
```

単体テストはデータ不要。smoke は変換済みデータと初期重みを使用する。訓練・検証それぞれ 4 枚、batch 2、2 epoch で `.runtime/smoke/` に保存し、本比較から除く。
