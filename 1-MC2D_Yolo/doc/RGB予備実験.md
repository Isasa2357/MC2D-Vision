# RGB・seed 0 予備実験

YOLO26n-Pose、RGB 512 × 512、batch 64、seed 0、WSL2、AMP、AdamW、`compile=False`。上限を100 epochとして学習し、74 epochの保存後に手動で中断した。この記録は学習条件を検討するために使い、本実験の54回から除外する。公式テストは使用していない。

| epoch | 学習 Pose loss | 検証 Pose loss | 検証 Pose mAP50–95 |
|---:|---:|---:|---:|
| 10 | 1.46313 | 2.19834 | 50.269% |
| 18 | 0.97739 | 2.07532 | 53.543% |
| 33 | 0.54542 | 2.10287 | 53.046% |
| 74 | 0.22245 | 2.22188 | 51.166% |

検証 Pose mAP50–95 は18 epochで最高となり、74 epochまでに2.377ポイント低下した。検証 Pose loss も18 epochで最小。検証 Pose mAP の厳密な改善を待つ期間を15 epochと仮定すると、この記録では33 epochで停止し、18 epochの重みを採用する。これは既存ログに基づく試算であり、他形式や他のseedでの停止時期は未確定。

## 保管場所

すべて `1-MC2D_Yolo/` からの相対パス。ログと重みは Git 管理外。中断当時のパスを記録したファイルは、履歴保全のため書き換えていない。

- `results/preliminary/main_rgb_seed0_wsl_b64/` に学習ログ、入力例、実行条件を保存
- `weights/preliminary/main_rgb_seed0_wsl_b64/` に初期・途中・最終重みを保存。検証 Pose mAP 最高の重みは `best_pose.pt`、標準指標最高は `best.pt`、74 epochの中断時は `last.pt`
- `results/preliminary/snapshot_rgb_seed0/` に退避時点のコード・設定・メタデータ・依存関係と、元の44ファイルの SHA-256 一覧 `files.json` を保存

`results.csv` の SHA-256 は `fa2c62d0488d496cc90bf47799fb0fbd3bd0e3fff42521d2dfd5092e131b8d4c`。
