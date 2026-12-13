"""Fine-tune NLI-DeBERTa on QA-only, sentence-level RAGTruth labels.

Two independent sigmoid outputs [evident_conflict, baseless_info], weighted BCE,
response score = max over sentences. Model selection uses the VALIDATION split only;
this script never reads the test split.

Full run (Colab T4):
    python scripts/train_ft_nli.py --output-dir /content/drive/MyDrive/.../run1 --fp16

GPU smoke test (longest inputs -> realistic peak memory):
    python scripts/train_ft_nli.py --output-dir .../smoke --fp16 \
        --max-train-samples 512 --train-sample-strategy longest \
        --max-val-responses 100 --max-steps 40 --eval-steps 20 --save-steps 20 --logging-steps 5

Outputs in --output-dir:
    checkpoints/         Trainer checkpoints (resumable with --resume)
    best_model/          best checkpoint by validation response-level mean AP
    run_config.json      arguments, environment, data fingerprints, pos_weight
    log_history.json     losses, learning rate, eval metrics, GPU memory per log step
    train_summary.json   final summary (best metric, runtime, peak memory)
"""
import argparse
import json
import math
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from transformers import EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments, set_seed

import transformers
from ft_common import (DATA_DIR, LABELS, MAX_LEN, MODEL_ID, MODEL_REVISION, PadCollator, SentenceDataset,
                       aggregate_max, best_f1_threshold, build_model, encode_split, encoding_fingerprint,
                       load_tokenizer, ranking_metrics, response_arrays)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--head-init", choices=["nli", "random"], default="nli")
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    # optimisation
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--per-device-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2, help="effective batch = per-device-batch * grad-accum")
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--pos-weight", choices=["sqrt", "full", "none"], default="sqrt",
                    help="BCE pos_weight per label: sqrt(neg/pos) (default), neg/pos, or 1")
    ap.add_argument("--fp16", action="store_true", help="mixed precision (CUDA only)")
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    ap.add_argument("--no-group-by-length", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    # evaluation / checkpointing
    ap.add_argument("--eval-steps", type=int, default=500)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--logging-steps", type=int, default=50)
    ap.add_argument("--save-total-limit", type=int, default=2)
    ap.add_argument("--early-stopping-patience", type=int, default=4, help="in evaluations (~1 epoch at defaults)")
    ap.add_argument("--no-eval-on-start", action="store_true",
                    help="skip the step-0 evaluation (with --head-init nli it is the untrained zero-shot control)")
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in output-dir")
    ap.add_argument("--dataloader-workers", type=int, default=2)
    ap.add_argument("--cpu", action="store_true", help="force CPU (local code-path tests only)")
    # smoke-test subsetting
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--train-sample-strategy", choices=["random", "longest"], default="random")
    ap.add_argument("--max-val-responses", type=int, default=None, help="first N validation responses")
    return ap.parse_args()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def device_name(force_cpu=False):
    if force_cpu:
        return "cpu"
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.get_device_name(0)}"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def memory_stats():
    if torch.cuda.is_available():
        return {"gpu_mem_alloc_gb": round(torch.cuda.memory_allocated() / 2**30, 3),
                "gpu_mem_peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "gpu_mem_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3)}
    if torch.backends.mps.is_available():
        return {"mps_mem_alloc_gb": round(torch.mps.current_allocated_memory() / 2**30, 3),
                "mps_driver_mem_gb": round(torch.mps.driver_allocated_memory() / 2**30, 3)}
    return {}


class MemoryLogger(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs is not None:
            logs.update(memory_stats())


class WeightedBCETrainer(Trainer):
    def __init__(self, *a, pos_weight=None, **kw):
        super().__init__(*a, **kw)
        self.pos_weight = pos_weight
        self.model_accepts_loss_kwargs = False  # mean loss per batch; Trainer divides by grad-accum steps

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits.float()
        pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.float(), pos_weight=pw)
        return (loss, outputs) if return_outputs else loss


def make_compute_metrics(val_records, val_encoded):
    def compute_metrics(eval_pred):
        logits = eval_pred.predictions
        probs = 1 / (1 + np.exp(-np.asarray(logits, dtype=np.float64)))
        sent_y = np.array([e.labels for e in val_encoded])
        ids, y, s = response_arrays(val_records, aggregate_max(val_encoded, probs))
        out = {}
        aps = []
        for k, name in enumerate(LABELS):
            rm = ranking_metrics(y[:, k], s[:, k])
            sm = ranking_metrics(sent_y[:, k], probs[:, k])
            _, f1 = best_f1_threshold(y[:, k], s[:, k])
            out[f"resp_{name}_ap"] = rm["average_precision"]
            out[f"resp_{name}_auroc"] = rm["auroc"]
            out[f"resp_{name}_oracle_f1"] = f1  # threshold tuned on this same set: monitoring only
            out[f"sent_{name}_ap"] = sm["average_precision"]
            aps.append(rm["average_precision"])
        out["resp_mean_ap"] = float(np.nanmean(aps))
        return out

    return compute_metrics


def main():
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = load_tokenizer(args.model_id, args.revision)
    train_records, train_enc = encode_split("train", tok, args.data_dir, args.max_len)
    val_records, val_enc = encode_split("val", tok, args.data_dir, args.max_len)
    fingerprints = {"train_full": encoding_fingerprint(train_enc), "val_full": encoding_fingerprint(val_enc)}

    if args.max_train_samples:
        if args.train_sample_strategy == "longest":
            train_enc = sorted(train_enc, key=lambda e: -e.n_tokens)[:args.max_train_samples]
        else:
            train_enc = random.Random(args.seed).sample(train_enc, min(args.max_train_samples, len(train_enc)))
    if args.max_val_responses:
        val_records = val_records[:args.max_val_responses]
        keep = {str(r["id"]) for r in val_records}
        val_enc = [e for e in val_enc if e.response_id in keep]

    y = np.array([e.labels for e in train_enc], dtype=float)
    pos, neg = y.sum(0), len(y) - y.sum(0)
    ratio = np.divide(neg, pos, out=np.ones(2), where=pos > 0)  # label with no positives -> weight 1
    pw = {"none": np.ones(2), "full": ratio, "sqrt": np.sqrt(ratio)}[args.pos_weight]
    pos_weight = torch.tensor(pw, dtype=torch.float)
    print(f"Device: {device_name(args.cpu)} | train sentences {len(train_enc)} (pos {pos.tolist()}) | "
          f"val responses {len(val_records)} / sentences {len(val_enc)} | pos_weight {np.round(pw, 3).tolist()}", flush=True)

    model = build_model(args.model_id, args.revision, args.head_init, args.seed)
    use_fp16 = args.fp16 and torch.cuda.is_available() and not args.cpu
    if args.fp16 and not use_fp16:
        print("WARNING: --fp16 requested but CUDA is unavailable; training in fp32.")

    targs = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        per_device_train_batch_size=args.per_device_batch,
        per_device_eval_batch_size=args.eval_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type="linear",
        fp16=use_fp16,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        group_by_length=not args.no_group_by_length,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="resp_mean_ap",
        greater_is_better=True,
        eval_on_start=not args.no_eval_on_start,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=args.dataloader_workers if torch.cuda.is_available() else 0,
        dataloader_pin_memory=torch.cuda.is_available(),
        use_cpu=args.cpu or not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    )

    run_config = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "effective_batch": args.per_device_batch * args.grad_accum,
        "pos_weight": pw.tolist(), "train_label_pos": pos.tolist(), "train_sentences": len(train_enc),
        "val_responses": len(val_records), "val_sentences": len(val_enc),
        "encoding_fingerprints": fingerprints, "git_commit": git_commit(), "device": device_name(args.cpu),
        "fp16": use_fp16, "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "labels": LABELS, "aggregation": "max over sentences",
        "test_split_used": False,
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")

    trainer = WeightedBCETrainer(
        model=model, args=targs,
        train_dataset=SentenceDataset(train_enc), eval_dataset=SentenceDataset(val_enc),
        data_collator=PadCollator(tok.pad_token_id),
        compute_metrics=make_compute_metrics(val_records, val_enc),
        callbacks=[MemoryLogger(), EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
        pos_weight=pos_weight,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    resume = args.resume and any((args.output_dir / "checkpoints").glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=True if resume else None)

    best_dir = args.output_dir / "best_model"
    trainer.save_model(str(best_dir))
    tok.save_pretrained(str(best_dir))

    history = trainer.state.log_history
    (args.output_dir / "log_history.json").write_text(json.dumps(history, indent=2) + "\n")
    losses = [h["loss"] for h in history if "loss" in h]
    summary = {
        "best_metric_resp_mean_ap": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "global_step": trainer.state.global_step,
        "epochs_completed": trainer.state.epoch,
        "train_runtime_s": result.metrics.get("train_runtime"),
        "train_samples_per_second": result.metrics.get("train_samples_per_second"),
        "first_logged_loss": losses[0] if losses else None,
        "last_logged_loss": losses[-1] if losses else None,
        "any_nan_loss": any(not math.isfinite(x) for x in losses),
        "wall_time_s": round(time.time() - t0, 1),
        **memory_stats(),
    }
    evals = [h for h in history if "eval_resp_mean_ap" in h]
    if evals:
        summary["eval_at_start"] = evals[0]
        summary["eval_last"] = evals[-1]
    (args.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
