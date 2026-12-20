# YOLO26n-Pose 学習時のメモリ使用量

WSL2、RTX 5070 Ti（16,303 MiB）、Ultralytics 8.4.250、PyTorch 2.16.0+cu132。対象は `main_rgb_seed0_wsl_b64` の最初の 2 epoch と 3 epoch 目の冒頭。512 × 512、21 関節、batch 64、AMP 有効、`compile=False`。学習プロセスは停止せず、設定も変更していない。

**判断**　専用 VRAM は予備実験と同水準。リークを示す継続的な増加は見られない。WSL2 のホスト RAM には大きな先読み領域とスワップ利用があり、こちらは削減を試す価値がある。

## 専用 VRAM

| 観測対象 | 1 epoch | 2 epoch |
|---|---:|---:|
| PyTorch 割当ピーク（MiB） | 6,818.26 | 6,818.33 |
| PyTorch 予約ピーク（MiB） | 8,714 | 8,716 |
| GPU 全体、学習中の中央値（MiB） | 9,884 | 9,825 |
| GPU 全体、検証中の中央値（MiB） | 10,964 | 11,067 |

本学習のピーク（ローカルの `results/main_rgb_seed0_wsl_b64/training/timing.csv`）は各 epoch 開始時から検証後の記録までの値。予備実験の 74 epoch（ローカルの `results/preliminary/main_rgb_seed0_wsl_b64/training/timing.csv`） は割当 6,818.26～6,818.33 MiB、予約 8,714～8,716 MiB。今回と最初の 2 epoch の値は両方とも一致する。

Ultralytics の `engine/trainer.py` の `_get_memory()` が進捗に表示する `7.37G` はその時点で PyTorch が予約している GiB。キャッシュを含む。[PyTorch のメモリ管理](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)のとおり、割当と予約は重複する。両ピークの時刻も同一とは限らない。GPU 全体のログ（ローカルの `results/main_rgb_seed0_wsl_b64/training/gpu_usage.csv`）は約 1 秒間隔で、Windows の描画や他アプリの分も含む。WSL の CUDA 計算プロセスは学習用の 1 件。検証は標準設定で batch 128。2 epoch 目の検証で約 11,100 MiB になり、3 epoch 目の学習で約 9,900 MiB に戻った。

## バッチサイズと中間データ

[WSL2 の学習ステップ比較](../profiling/wsl_compile/summary.csv) では、同じ eager 実行の割当ピークは batch 16 で 1,734 MiB、64 で 6,632 MiB。約 3.82 倍になった。これは検証を含まない短時間測定である。

モデルのパラメータは 4,069,344 個で FP32 重みは約 15.5 MiB。一方、勾配計算では各層の中間データを保持する。今回の `initial.pt` を CPU に読み込み、学習モード、channels-last、FP16 autocast、512 × 512 のゼロ入力で順伝播だけを実施した。`torch.autograd.graph.saved_tensors_hooks` で保存対象を取得し、同じストレージを最初に保存した層で一度だけ数えた。batch 1 で 99.68 MiB、2 で 191.41 MiB。差分の 64 倍を、バッチに比例する部分の概算とした。

| 最初に保存した層 | batch 64 換算（MiB） |
|---|---:|
| Backbone（0～10） | 2,618 |
| Neck（11～22） | 1,200 |
| Pose26 ヘッド（23、検出分岐も含む） | 2,052.88 |
| 合計 | 5,870.88 |

これは CPU での形状に基づく概算で、CUDA の実測内訳とは異なる。損失計算、逆伝播の作業領域、AdamW の状態などは含めていない。`Pose26` は学習時に one-to-many と one-to-one の両分岐で関節座標と不確かさを出力する。[独自ログ](../scripts/training_logs.py) は勾配ノルムと detach 済みのスカラー損失を epoch 単位で集計しており、各バッチの計算グラフを保持し続ける処理は確認されなかった。

## Windows の共有 GPU メモリと WSL2 の RAM

[Windows の共有 GPU メモリ](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/)はシステム RAM を使用する。観測時の VM プロセスは専用 7,912 MiB、共有 6,244 MiB。WSL2 側でも学習プロセスの `RssShmem` は約 6,244 MiB。`/proc/436/maps` に 64 MiB と 128 MiB の共有マッピングが各 32 個あった。

| 先読み | batch | workers × prefetch_factor | uint8 画像のサイズ／バッチ | 2 の累乗に切り上げた場合の合計 |
|---|---:|---:|---:|---:|
| 学習 | 64 | 8 × 4 | 48 MiB | 32 × 64 MiB = 2 GiB |
| 検証 | 128 | 16 × 2 | 96 MiB | 32 × 128 MiB = 4 GiB |

インストール済みの Ultralytics の `engine/trainer.py`、`models/yolo/detect/train.py`、`data/build.py` で検証時の倍増、先読み数、`pin_memory=True`、イテレータの継続利用を確認した。PyTorch の `ATen/core/CachingHostAllocator.h` にあるホストメモリの丸めを適用するとサイズと個数が一致する。したがって約 6 GiB は両ローダーの転送用ホストメモリが主因と推定する。個々の確保元の追跡は行っていない。

2 epoch 目の学習後半から 3 epoch 目の冒頭までの 33 秒で、WSL2 の利用可能 RAM は 1.43～1.87 GiB、使用中のスワップは 2,176 → 2,271 MiB。`/proc/vmstat` の増分は読み込み約 4.6 MiB、書き出し約 106 MiB。WSL2 全体の値であり、学習速度への影響量は未測定。

**次の候補**　現行の比較条件は維持する。次回の独立した速度測定では、まず学習 batch 64 のまま workers を 8 から 4 に変更すると、検証側も 16 から 8 になり、先読み用ホストメモリは同じ計算で約 3 GiB に減る見込み。学習時間、検証時間、スワップの増分を比較する。専用 VRAM の削減が必要な場合は学習と検証のバッチサイズを分けて検討する。
