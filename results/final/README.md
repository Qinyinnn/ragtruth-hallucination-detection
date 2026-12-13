# Final test results

`final_comparison.csv` records the final held-out test metrics supplied for the COMS4705 project. Values are transcribed as reported; no aggregates are recalculated from rounded metrics. The test split was evaluated once after model selection and both systems' thresholds were frozen on validation.

| Model | Conflict F1 | Baseless F1 | Macro F1 | Mean AP |
|---|---:|---:|---:|---:|
| Same-input zero-shot | 0.0399 | 0.3881 | 0.2140 | 0.1722 |
| Fine-tuned NLI (seed 42) | 0.1389 | 0.7138 | 0.4264 | 0.4296 |

## Google Drive artifacts

The existing run is stored at `/content/drive/MyDrive/coms4705_ragtruth/runs/qa_nli_warm_seed42`.

- Keep `best_model/` in Drive; the final evaluation notebook loads it there. Do not copy model weights into Git.
- Keep the fine-tuned validation thresholds at `eval_val/thresholds.json` and the same-input zero-shot validation thresholds at `zero_shot_same_input/eval_val/thresholds.json`. Both must be full-validation thresholds, not smoke-test or subset thresholds.
- The notebook expects `data/processed/qa_test_sentences.jsonl` under `/content/drive/MyDrive/coms4705_ragtruth/`. Verify it against the manifest before any optional evaluation.
- For a complete auditable archive, copy only `eval_test/metrics.json` and `zero_shot_same_input/eval_test/metrics.json` from Drive into this folder as `finetuned_test_metrics.json` and `same_input_zero_shot_test_metrics.json`. Also copy the two `thresholds.json` files above if the evaluation provenance needs to be archived. The summary CSV above is already recorded; the raw test metric files are not present in the repository workspace.

Do not copy checkpoints, generated datasets, response/sentence prediction JSONL files, or other large caches into the repository. The final test has already been run; the notebook's evaluation switch is off by default and must remain off for routine submission preparation.
