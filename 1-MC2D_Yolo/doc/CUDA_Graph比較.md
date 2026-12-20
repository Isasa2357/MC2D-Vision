# CUDA Graph 単体の同一性と学習速度

**今回の5形式比較は `compile=False`、CUDA Graph 無効で統一することを推奨する。** 通常実行に対して CUDA Graph の定常速度は3.04%上がったが、同一の初期値・入力順でも18ステップ目の勾配と重みに差が出た。事前に置いた「完全一致、かつ少なくとも5%の速度向上」という採用目安を満たさない。今回比較したのは PyTorch の `make_graphed_callables` を用いた実装。CUDA Graph 全般が精度を変えるとまでは言えない。

[予備実験の保管先](RGB予備実験.md) ・ [集計JSON](../profiling/cuda_graph/comparison.json) ・ [再測定](../profiling/cuda_graph/repeat_comparison.json) ・ [最初の差](../profiling/cuda_graph/onset.json)

## 実験条件

- Ubuntu 22.04 / WSL2、RTX 5070 Ti、PyTorch 2.16.0+cu132、Ultralytics 8.4.250。両方式ともコンパイル無効、AMP、決定論設定有効、AdamW、学習ワーカー8、batch 64、512 × 512、seed 0。
- 事前学習済み `yolo26n-pose.pt` から各方式を別プロセスで初期化した。100 epoch設定と3 epochのウォームアップを維持し、冒頭3 epochだけを実測。学習44,820枚、検証4,980枚を毎回使用し、公式テストは未使用。検証後の次epochへの復帰も含む。
- 実際の `train.py` と `LoggedPoseTrainer` を使用。両方で事前に確認済みの AMP 互換チェックを省略し、既存の検証済みデータを使用。計測用のログと重みは一時ディレクトリに隔離。元の学習スクリプト、実験計画の終了規則、予備実験の重みを変更していない。
- CUDA Graph はネットワークの順伝播・逆伝播に適用。バッファと乱数状態を保存し、キャプチャ準備の後に復元した。損失・動的な正解割当、勾配計測、AMPの更新制御、クリッピング、AdamW、EMA、検証は通常実行。各epochの最終20枚は通常経路に戻した。合計2,103ステップのうち2,100ステップがグラフ経路。
- 初期状態と入力順を SHA-256 で照合。全ステップで合計・内訳の損失（FP32）、学習率、AMPスケール、バッチサイズを記録。各epochの1、2、10、16、32、100、350、700、701バッチ目で入力と教師、予測、スケール解除前後の勾配、全重みとバッファ、AdamW、EMA、スケーラ、CPU・GPU乱数状態を照合した。テンソルは論理順に並べた生バイト列を使用した。

## どこで差が出たか

初回の3 epoch比較は通常 → Graph、追加の224ステップは Graph → 通常の順に実施した。各方式を自身の初回と比較すると、最初の224ステップすべてで損失が一致し、共通のチェック位置でも保存したハッシュが一致した。一方、異なる方式の間では2回とも28ステップ目に初めて損失が異なった。

追加測定では最初の32ステップについて、全パラメータのスケール付き勾配と更新後のモデル状態を毎回比較した。1〜17ステップは一致。18ステップ目の最初の差は Pose26 の関節座標の不確かさを予測する枝 `model.23.cv4_sigma.1.bias` の添字7だけにあった。

| 18ステップ目 | 通常 | CUDA Graph | 絶対差 |
|---|---:|---:|---:|
| AMPスケール付き勾配 | −48.1875 | −48.21875 | 0.03125 |
| スケール64を除いた勾配（換算） | −0.7529296875 | −0.75341796875 | 0.00048828125 |
| 更新後のパラメータ | 0.8703391552 | 0.8703389764 | 1.788 × 10⁻⁷ |

28ステップ目の損失は 1628.343994 と 1628.344116。2,103ステップのうち2,076ステップで損失のビット列に差があった。全27チェック位置でデータ・乱数状態・スケーラは一致し、32ステップ目以降の23か所では予測・勾配・重み・バッファ・AdamW・EMAに差があった。AMPによる更新見送りは両方とも先頭10回のみ。各epochの更新回数は691、701、701。

**原因の限界**　最初の差は小さく、演算順序や丸めの違いと整合する。ただし、カーネル単位で原因を確定していない。グラフ側で PyTorch から `AccumulateGrad` のストリーム不一致による追加同期の可能性が警告された。警告を隠さず計測を続けた。この警告が数値差の原因だという証拠はない。

| epoch | 通常の検証 Pose mAP50–95 | Graphの検証 Pose mAP50–95 | Graph − 通常 |
|---:|---:|---:|---:|
| 1 | 10.602% | 7.736% | −2.866 pt |
| 2 | 23.917% | 24.874% | +0.957 pt |
| 3 | 29.804% | 33.135% | +3.331 pt |

最初の3 epochはウォームアップ中。差の符号も変化しており、最終精度の優劣は判定できない。各方式の最終精度を比較するには、同じ条件で複数seedの学習が必要になる。

## 学習速度とメモリ

| 指標 | 通常 | CUDA Graph |
|---|---:|---:|
| 定常速度（54区間） | 393.38 枚/秒 | 405.33 枚/秒 |
| 定常速度の再測定（4区間） | 393.80 枚/秒 | 409.80 枚/秒 |
| 学習時間合計（3 epoch） | 368.58 秒 | 357.49 秒 |
| 検証時間合計 | 35.66 秒 | 36.86 秒 |
| 学習＋検証時間 | 404.24 秒 | 394.35 秒 |
| PyTorchピーク予約量 | 8,718 MiB | 9,942 MiB |
| 学習区間のGPU使用率中央値 | 75% | 77% |

定常速度は各epochの32バッチ単位の完全な区間のうち、最初の区間と状態のハッシュ計測を含む区間を除き、合計110,592枚を合計時間で割った。各区間でCUDA同期を行い、先頭バッチの取得は計時開始前。再測定では両条件とも先頭32ステップの比較用保存を除外。区間は同一プロセス内の連続測定であり、独立した反復試行とは扱わない。

学習時間合計には初回処理、Graph側の準備とキャプチャ約2.94秒、比較用の診断処理を含む。学習＋検証時間の短縮は9.89秒（2.45%）。環境の起動、事前の全ファイル検査、epoch末の重み保存はこの合計に含めない。計測処理を含むため通常の本学習の所要時間とは区別する。

## 追加の確認

**74 epochからの再開**　予備実験の同じ `last.pt` を読み、別々の一時領域で75 epoch目の冒頭192ステップを実行した。全ステップの損失が一致し、7検査位置の予測・勾配・重み・バッファ・EMAも一致したが、100・192ステップ目のAdamWの状態ハッシュが異なった。定常速度は通常388.20枚/秒、Graph 403.45枚/秒（3区間）。再開試験は通常とGraphの比較であり、中断前から継続した場合との一致を調べる試験ではない。[再開比較](../profiling/cuda_graph/resume_comparison.json)

**入力形式別の短い確認**　各形式の最初の64ステップを同じ初期重みから比較した。RGB以外の4形式では実際の各画像を読み、RGBラベルキャッシュのハッシュと全ラベルファイルのバイト一致を確認して、画像パスだけをメモリ上で差し替えた。短い区間で一致しても、その後の一致は保証しない。

| 形式 | 最初の64バッチの損失 | モデル・更新状態の比較 |
|---|---|---|
| [rgb](../profiling/cuda_graph/comparison.json) | 28ステップ目から差あり | 詳細確認の18ステップ目から重みに差あり |
| [gray1](../profiling/cuda_graph/gray1_comparison.json) | 一致 | 6か所すべて一致 |
| [gray3](../profiling/cuda_graph/gray3_comparison.json) | 一致 | 6か所すべて一致 |
| [bayer1](../profiling/cuda_graph/bayer1_comparison.json) | 一致 | 6か所すべて一致 |
| [bayer3](../profiling/cuda_graph/bayer3_comparison.json) | 一致 | 64ステップ目に重み、AdamW、EMAの不一致を検出 |

RGB以外の確認位置は1、2、10、16、32、64ステップ目。bayer3 の差が生じた正確な時点は未特定。主比較の bayer3 と gray3 のうち片方で早期に差が観測された。方式を混在させず、同一の学習方式と終了・重み選択規則を5形式 × 3 seedで共有することを勧める。

## 再現と記録

各測定は独立したコマンドで行う。レポートとJSON・CSV・[損失の比較グラフ](../profiling/cuda_graph/comparison.html)はリポジトリに保存した。各条件の `.log` はローカルのみ。検証用のチェックポイントは一時領域で破棄し、予備実験から再開する試験でも元のファイルを変更しない。

```bash
cd ~/MC2D/1-MC2D_Yolo/profiling
source ../../.venv/bin/activate
export OMP_NUM_THREADS=2
```

通常実行

```bash
python -u benchmark_graph.py eager --out cuda_graph/new_eager
```

CUDA Graph

```bash
python -u benchmark_graph.py graph --out cuda_graph/new_graph
```

比較のみ

```bash
python compare_graph.py cuda_graph/new_eager cuda_graph/new_graph
```

追加確認も1条件ずつ指定できる。各行は個別に実行し、条件ごとに未使用の出力名を選ぶ。`diagnose_graph.py` の2条件では、共通の空の作業ディレクトリを指定すると、2回目の実行後に最初の不一致の概要が `onset.json` に記録される。生テンソルの一時ファイルは両方で約2 GiBを使う。

```bash
python -u diagnose_graph.py graph --scratch /tmp/mc2d-recheck --out recheck/repeat_graph
```

```bash
python -u diagnose_graph.py eager --scratch /tmp/mc2d-recheck --out recheck/repeat_eager
```

```bash
python -u benchmark_resume.py graph --out recheck/resume_graph
```

```bash
python -u benchmark_graph_format.py eager --format gray1 --steps 64 --out recheck/gray1_eager
```

再開・入力形式確認の対照条件も同じスクリプトで `eager` と `graph` を切り替えて別の出力名で実行する。再開試験には退避済みの74 epochチェックポイント、入力形式確認には今回検査したRGBのローカルラベルキャッシュが必要。

[通常・Graph共通の計測コード](../profiling/benchmark_graph.py) ・ [CUDA Graph実装](../profiling/network_graph.py) ・ [数値差の詳細確認](../profiling/diagnose_graph.py) ・ [再開時の確認](../profiling/benchmark_resume.py) ・ [形式別の確認](../profiling/benchmark_graph_format.py) ・ [集計コード](../profiling/compare_graph.py)
