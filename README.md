# DGM Spring 2026 Face Generation Challenge — FastGAN Final Code

This repository contains the code and configuration needed to reproduce the final FastGAN submission pipeline.

**Final selected model:** FastGAN / FastGAN-lite 128×128  
**Final leaderboard score:** FID 85.4896, IS 3.4961, KID 0.0556, TopPR 0.7687

## Important note about model weights

The trained checkpoint `checkpoint_final.pt` is **not included in this public GitHub upload** because it is a large model-weight artifact. It is provided separately in the final reproducibility package submitted for evaluation.

Expected checkpoint location after unpacking the separate reproducibility package:

```text
checkpoints/checkpoint_final.pt
```

## Final generation command

```bat
python scripts\generate_fastgan_candidate_submission.py --label clean_z115_seed20260515_raw --checkpoint checkpoints\checkpoint_final.pt --config configs\fastgan_128.yaml --outdir outputs\candidate_clean_z115_seed20260515_raw --num-images 1000 --seed 20260515 --z-scale 1.15 --use-ema false --batch-size 32 --resolution 128
```

## Validation and zip creation

```bat
python scripts\validate_submission.py --input outputs\candidate_clean_z115_seed20260515_raw --recommended-resolution 128
python scripts\make_submission_zip.py --input outputs\candidate_clean_z115_seed20260515_raw --output outputs\final_submission_fastgan_z115.zip --recommended-resolution 128
python scripts\validate_submission.py --input outputs\final_submission_fastgan_z115.zip --recommended-resolution 128
```

## Reproducibility details

- seed: `20260515`
- z-scale: `1.15`
- EMA: `false`
- resolution: `128`
- final checkpoint path used in the original project: `outputs\fastgan_runs\fastgan_128\checkpoint_final.pt`
- config: `configs\fastgan_128.yaml`
- metadata copy: `metadata/metadata.json`

## Full reproduction notes

See [`README_REPRODUCE.md`](README_REPRODUCE.md) for the detailed package-level reproduction guide.
