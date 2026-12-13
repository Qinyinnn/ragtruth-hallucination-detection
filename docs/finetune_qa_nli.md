# QA-only Sentence-level Fine-tuning of NLI-DeBERTa

Status: QA-only fine-tuning (seed 42), full validation evaluation, and the final held-out test evaluation are complete. The test split was used once after model selection and thresholds were frozen on validation; it must not be used for further tuning.

## 1. Task setup

| Item | Decision |
|---|---|
| Data | QA only: `data/processed/qa_{train,val}_sentences.jsonl` (read-only) |
| Checkpoint | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` @ `6f5cf0a2b59cabb106aca4c287eed12e357e90eb` |
| Unit | One response sentence |
| Premise | `Question: {query}\n\nPassages: {context}` (full source context) |
| Hypothesis | The response sentence |
| Outputs | Two independent sigmoid outputs: `[evident_conflict, baseless_info]` |
| Loss | `BCEWithLogits`, `pos_weight = sqrt(neg/pos)` per label (train: 8.19 conflict, 3.18 baseless) |
| Response score | Max over the response's sentences, per label (soft OR) |
| Thresholds | Per label, maximise F1 on **validation**; reused unchanged on test |
| Model selection | Validation response-level mean average precision |

## 2. Sentence labels

A sentence is positive for a label if **any** original RAGTruth span of that type overlaps it. This is the same definition as `scripts/audit_sentence_labels.py` and `docs/RAGTruth_Labeling_and_Aggregation_Decisions.md`. Response-level labels are never copied to sentences. Sentences without an overlapping span are negatives, including those in positive responses.

The labels OR-reconstruct the original response labels with **zero mismatches in train, validation and test**. `ft_common.validate_record` re-checks this on every load and raises on any mismatch.

| Train sentence labels `[conflict, baseless]` | Count |
|---|---:|
| `[0,0]` | 27,180 |
| `[0,1]` | 2,710 |
| `[1,0]` | 420 |
| `[1,1]` | 26 |

Inspecting partial overlaps showed that they are mostly genuine:

- A wrong number or entity inside a longer sentence.
- A list item or code line inside a multi-sentence fabricated span.

Only 29 of 3,258 train overlaps are fragments of fewer than 2 words from multi-sentence spans. No overlap-fraction threshold is applied.

## 3. Inputs longer than 512 tokens

Measured with the actual tokenizer and the question included (`scripts/audit_ft_inputs.py`, saved in `results/finetune_qa_nli/input_audit_train_val.json`):

| Split | Sentences | > 512 without question | **> 512 with question** | Responses affected |
|---|---:|---:|---:|---:|
| Train | 30,336 | 615 | **1,022 (3.37%)** | 181 |
| Val | 5,407 | 56 | **178 (3.29%)** | 32 |

The counts without the question match `data/processed/sentence_audit.json` exactly.

**Overflow strategy (deterministic):**

1. Drop whole evidence sentences, never parts of sentences and never the end of the context.
2. Drop in ascending order of this key: content words shared with the hypothesis, then content words shared with the question, then longer sentences first, then later sentences first.
3. Keep the remaining sentences in their original order. Text between adjacent kept sentences is preserved; a gap left by dropped sentences becomes ` ... `.
4. The question and the hypothesis are never truncated.

**Audit results:**

| Measure | Train | Val |
|---|---|---|
| Evidence sentences dropped per affected input (median / max) | 2 / 10 | 1 / 6 |
| Evidence sentences kept in affected inputs | 88.0% | 94.8% |
| Inputs that had to drop a sentence sharing any content word with the hypothesis | 144 (0.47%) | 7 (0.13%) |

- All encoded inputs are ≤ 512 tokens and end with the intact hypothesis.
- Two encoding passes give identical SHA-256 fingerprints (stored in `configs/ft_data_manifest.json`).
- `eval_ft_nli.py` reports a sensitivity analysis that excludes responses with any affected sentence.

## 4. Head initialisation

`--head-init nli` (default) replaces the 3-way NLI head with a 2-unit head initialised as:

```
w_conflict = w_contradiction - w_entailment     b_conflict = b_contradiction - b_entailment
w_baseless = w_neutral       - w_entailment     b_baseless = b_neutral       - b_entailment
```

At step 0 the logits are therefore exactly `log P(contradiction)/P(entailment)` and `log P(neutral)/P(entailment)`; this was checked numerically (max difference 2e-6). With this head, the step-0 evaluation is the untrained, same-input zero-shot control.

`--head-init random` uses the standard N(0, 0.02) weights and zero bias. It is required for checkpoints without an NLI head, such as `microsoft/deberta-v3-base`, and requesting `nli` for such a checkpoint raises an error.

### NLI Neutral is not RAGTruth Baseless Info

The warm start is only an **initialisation**. Fine-tuning re-learns both outputs from RAGTruth spans, and results must not be read as "the model's neutral class".

- **Different reference text.** NLI "neutral" is judged against one premise. RAGTruth Baseless Info is judged against the whole retrieved context. A claim can be neutral against the passages yet not labelled baseless, for example harmless framing ("Based on the passages…"), hedges, refusals or common knowledge the annotators accepted. It can also be entailed by a fragment yet baseless overall.
- **Different granularity.** Annotations are spans, often a few words inside an otherwise supported sentence. NLI judges a whole hypothesis.
- **Exclusive versus independent labels.** NLI classes are mutually exclusive. RAGTruth labels are independent: 26 train sentences are both conflict and baseless.
- **Conflict also differs.** `evident_conflict` includes Subtle Conflict annotations, which are not necessarily what an NLI model calls contradiction.

## 5. Training configuration (Colab L4)

| Setting | Value |
|---|---|
| Precision | fp16 mixed precision |
| Gradient checkpointing | **Off** for the full run (smoke test: off 12.6 samples/s and 8.66 GB peak reserved, on 8.5 samples/s and 4.87 GB, on the 512 longest inputs); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Batch | 8 per device × 2 accumulation = 16 effective |
| Length-grouped batches | Yes, with dynamic padding |
| Learning rate | 2e-5, linear decay, 10% warmup |
| Weight decay | 0.01 |
| Epochs | 3 |
| Seed | 42 |
| Evaluation / checkpoints | Every 474 steps on the **full** validation split (1,896 steps per epoch, so 4 evaluations per epoch and the final step is evaluated) |
| Early stopping | Patience 4 evaluations (about 1 epoch) |
| Checkpoints kept | `save_total_limit=2`; best model reloaded at the end |
| Storage | All outputs on Google Drive; `--resume` continues after a disconnect |

### GPU smoke test (Colab T4)

40 optimizer steps on the 512 longest training inputs (fp16, effective batch 16), plus a 10-step probe without gradient checkpointing:

| | Gradient checkpointing on | Off |
|---|---|---|
| Throughput (longest inputs) | 8.5 samples/s | 12.6 samples/s |
| Peak reserved GPU memory | 4.87 GB | 8.66 GB |
| Upper-bound time per epoch (30,336 sentences) | ~59 min | ~40 min |

No NaN losses. On 100 validation responses: macro F1 0.395, mean AP 0.330. These numbers only check that the pipeline works (tiny, length-biased subset; F1 thresholds tuned on the same 100 responses), so they are not a model comparison.

## 6. Evaluation and test-set protection

- `train_ft_nli.py` reads only train and validation.
- `eval_ft_nli.py --split test` refuses to run unless all of these hold:
  - `--confirm-final-test` is given;
  - `--val-dir/thresholds.json` comes from a **full** (not subset) validation run of the **same** checkpoint;
  - it covers every compared system.

  These checks run **before** any test data is read.
- Metrics:
  - per label: precision, recall, F1, AUROC and AP, plus macro-F1 and exact match;
  - sentence-level metrics;
  - 95% bootstrap confidence intervals that resample responses;
  - paired bootstrap deltas against comparison systems.
- **Fair comparison with zero-shot.** `--zero-shot-pairs` converts the frozen-baseline pair cache into continuous response scores:
  - conflict = max over sentences of the max over evidence of P(contradiction);
  - baseless = max over sentences of (1 − max over evidence of P(entailment)).

  These scores get the same validation-tuned thresholds and the same bootstrap.
- `predictions.jsonl` uses the shared `{"response_id", "predicted_labels"}` format, so `scripts/metrics_report.py` can read it without changes.

### Same-input zero-shot control and final test results

The same-input zero-shot control uses `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` at the pinned revision, the same sentence-level input construction, and the NLI-derived two-output head before QA fine-tuning. Its thresholds were selected on validation and reused unchanged for the test run. The fine-tuned model also reused its validation-selected thresholds. The held-out test was evaluated once after these choices were fixed; no test results were used for tuning.

| Model | Conflict F1 | Baseless F1 | Macro F1 | Mean AP |
|---|---:|---:|---:|---:|
| Same-input zero-shot | 0.0399 | 0.3881 | 0.2140 | 0.1722 |
| Fine-tuned NLI (seed 42) | 0.1389 | 0.7138 | 0.4264 | 0.4296 |

These are the reported final metrics, transcribed without recomputing aggregates from the rounded per-label values. See [the final results summary](../results/final/README.md) and [the final evaluation notebook](../colab/final_evaluation.ipynb) for the recorded comparison and reproduction workflow.

The existing Colab artifacts are stored under `/content/drive/MyDrive/coms4705_ragtruth/runs/qa_nli_warm_seed42`. The checkpoint and validation threshold files remain in Drive; do not add checkpoints, generated datasets, or prediction caches to Git.

### Full-run validation results

The completed evaluation covers 774 QA responses and 5,407 response sentences. These are validation results, not held-out test results. They do not establish improvement over the zero-shot baseline; a fair comparison has not yet been completed.

| Metric | Result |
|---|---:|
| Macro F1 | 0.5032 |
| Mean Average Precision | 0.4850 |
| Exact Match Accuracy | 0.7739 |

| Label | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|
| Evident Conflict | 0.2466 | 0.3396 | 0.2857 | 0.7712 | 0.2156 |
| Baseless Info | 0.7457 | 0.6973 | 0.7207 | 0.8923 | 0.7545 |

## 7. Files

| File | Purpose |
|---|---|
| `scripts/ft_common.py` | Labels, input building and overflow handling, dataset/collator, model and head initialisation, metrics |
| `scripts/audit_ft_inputs.py` | Data/label validation and overflow audit |
| `scripts/train_ft_nli.py` | Fine-tuning |
| `scripts/eval_ft_nli.py` | Scoring, aggregation, threshold tuning, metrics, comparisons |
| `colab/ft_qa_nli_runner.ipynb` | Colab runner: Drive, data check, audit, smoke test, gated full run |
| `configs/ft_data_manifest.json` | Expected data hashes and encoding fingerprints |
| `requirements-ft.txt` | Pinned fine-tuning dependencies |
