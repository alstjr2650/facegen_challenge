# FastGAN Results Table

Known leaderboard results. Do not add unverified values.

| Label | Model | Checkpoint / Setting | Seed | z_scale | EMA | FID ↓ | IS ↑ | KID ↓ | TopPR ↑ | Notes |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|
| baseline_fid90 | FastGAN | Baseline FastGAN candidate | 20260515 | MISSING / TODO | MISSING / TODO | 90.5239 | 3.2423 | 0.0620 | 0.7627 | Known baseline result |
| candidate_baseline_seed20260515_z10_ema | FastGAN | z=1.0 EMA candidate | 20260515 | 1.0 | true | 89.6263 | 3.3005 | 0.0617 | 0.7262 | Improved FID/IS/KID over baseline but lower TopPR |
| clean_z115_seed20260515_raw | FastGAN | `outputs\fastgan_runs\fastgan_128\checkpoint_final.pt` | 20260515 | 1.15 | false | 85.4896 | 3.4961 | 0.0556 | 0.7687 | Final best candidate |

Metric deltas between final z=1.15 raw candidate and z=1.0 EMA candidate:

| Metric | z=1.0 EMA | z=1.15 raw | Difference | Direction |
|---|---:|---:|---:|---|
| FID ↓ | 89.6263 | 85.4896 | -4.1367 | Better |
| IS ↑ | 3.3005 | 3.4961 | +0.1956 | Better |
| KID ↓ | 0.0617 | 0.0556 | -0.0061 | Better |
| TopPR ↑ | 0.7262 | 0.7687 | +0.0425 | Better |

