# Final Model Summary

## Final Selected Model

FastGAN is the final selected model for the DGM Spring 2026 Face Generation Challenge.

## FastGAN Score

| Submission | FID | IS | KID | TopPR | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline FastGAN | 90.5239 | 3.2423 | 0.0620 | 0.7627 | Best TopPR so far |
| Latest FastGAN | 89.6263 | 3.3005 | 0.0617 | 0.7262 | Better FID/IS/KID, lower TopPR |

## Why FastGAN Was Selected

FastGAN was selected because it is the best reliable local model and performed better than ProjectedGAN in leaderboard behavior.

## FastGAN Metric Trade-Off

The latest FastGAN submission improved FID, IS, and KID, but TopPR dropped from 0.7627 to 0.7262. This likely indicates a fidelity-diversity trade-off: lower FID/KID and higher IS may reflect sharper or more classifiable faces, while lower TopPR may indicate reduced coverage/diversity or mild mode collapse.

## Planned Response

Run controlled FastGAN ablations rather than adding new models:

- seed sweep,
- z-scale/truncation sweep,
- EMA vs raw generator check,
- earlier/later checkpoint selection,
- reproducibility registration for every submitted ZIP.

## Why ProjectedGAN Was Not Selected

ProjectedGAN was tested, but it did not improve the leaderboard score.

## Why DDPM Was Not Selected

DDPM worked technically, but sampling was slow and sample quality was poor.

## Why Flow Matching Was Not Selected

Flow Matching was added only as an experimental baseline. It was too slow/low quality for the deadline and is not part of the final submission route.

## Why StyleGAN2-ADA Was Not Selected

StyleGAN2-ADA remained a strong quality target in principle, but local Windows CUDA/MSVC/nvcc compatibility prevented reliable training.

## Reproducibility Notes

- Final checkpoint: record in `outputs/final_selected_model/final_selection.json`.
- Exact seed: record in `metadata.json` and `final_selection.json`.
- Config: `configs/fastgan_128.yaml`.
- Inference code: `scripts/generate_final_fastgan_submission.py`.
- Public GitHub repository should include code, environment files, report notes, and reproducibility commands.
