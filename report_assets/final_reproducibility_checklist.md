# Final Reproducibility Checklist

| Item | Status | Evidence / TODO |
|---|---|---|
| Final selected model recorded | PASS | FastGAN selected as final model family |
| Final checkpoint exists | PASS / VERIFY LOCALLY | `outputs\fastgan_runs\fastgan_128\checkpoint_final.pt` |
| Final checkpoint hash recorded | PASS | `bf12a871aba59e8a235df2a1ed061554ffdf0902673ec029a9d0e77daa878f46` from metadata |
| Final config exists | PASS | `configs\fastgan_128.yaml` |
| Final config hash recorded | PASS | `ac3866fdfa05295857a653a27d856380bb16539d1a6008c6314e51832be7e221` from metadata |
| Final metadata exists | PASS | `outputs\candidate_clean_z115_seed20260515_raw\metadata.json` |
| Seed recorded | PASS | `20260515` |
| z_scale recorded | PASS | `1.15` |
| EMA setting recorded | PASS | `use_ema=false`, `ema_loaded=false` |
| Generation command recorded | PASS | See report context section F |
| Final image folder validated | PASS | `outputs\candidate_clean_z115_seed20260515_raw` passed folder validation |
| Final flat submission zip exists | MISSING / TODO | Create `outputs\final_submission_fastgan_z115.zip` using `make_submission_zip.py` |
| Existing clean candidate zip is leaderboard-safe | FAIL | `outputs\candidate_clean_z115_seed20260515_raw.zip` contains a nested folder and should not be submitted |
| Final zip validated | MISSING / TODO | Run validation after creating `outputs\final_submission_fastgan_z115.zip` |
| Reproducibility check run | MISSING / TODO | Run `verify_fastgan_reproducibility.py` on first 16 images |
| Final selection JSON updated | MISSING / TODO | Existing `outputs\final_selected_model\final_selection.json` appears stale |
| Artifact hashes updated | MISSING / TODO | Existing `artifact_hashes.json` appears stale |
| Final model weights under 5 GB | PASS / VERIFY LOCALLY | Checkpoint should be checked by packaging/hash script |
| No raw training images included in report bundle | PASS | Bundle excludes `data/raw_faces` |
| No generated 1,000-image folder included in report bundle | PASS | Bundle includes only selected small samples/previews |
| GitHub readiness checked | PASS WITH TODO | Structural check passed, but final selection/hashes should be refreshed |

Recommended final commands:

```bat
python scripts\make_submission_zip.py --input outputs\candidate_clean_z115_seed20260515_raw --output outputs\final_submission_fastgan_z115.zip --recommended-resolution 128
python scripts\validate_submission.py --input outputs\final_submission_fastgan_z115.zip --recommended-resolution 128
python scripts\verify_fastgan_reproducibility.py --checkpoint outputs\fastgan_runs\fastgan_128\checkpoint_final.pt --metadata outputs\candidate_clean_z115_seed20260515_raw\metadata.json --reference-dir outputs\candidate_clean_z115_seed20260515_raw --tmp-outdir outputs\repro_check_fastgan --num-check 16
```

