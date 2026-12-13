"""Score, aggregate and evaluate the sentence-level fine-tuned model.

Validation (model selection / threshold tuning):
    python scripts/eval_ft_nli.py --checkpoint RUN/best_model --split val --output-dir RUN/eval_val

Untrained control with the same input format (warm-started head, no training):
    python scripts/eval_ft_nli.py --checkpoint MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli \
        --head-init nli --split val --output-dir results/finetune_qa_nli/zero_shot_same_input_val

Final held-out test (ONLY after model selection and thresholds are frozen):
    python scripts/eval_ft_nli.py --checkpoint RUN/best_model --split test \
        --val-dir RUN/eval_val --output-dir RUN/eval_test --confirm-final-test

Thresholds are chosen on validation (max F1 per label, rule score >= t) and saved to
thresholds.json; the test run reuses them unchanged. Optional comparison systems
(--compare, --zero-shot-pairs) receive exactly the same treatment.

Outputs (output-dir):
    sentence_scores.jsonl   per-sentence probabilities + span-derived labels
    response_scores.jsonl   {"response_id", "scores": [conflict, baseless], "labels"}
    predictions.jsonl       {"response_id", "predicted_labels"} (shared baseline format)
    thresholds.json         (val only) per-system thresholds with provenance
    metrics.json            per-label P/R/F1/AUROC/AP + bootstrap 95% CIs, sentence-level,
                            no-overflow sensitivity subset, paired comparisons
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ft_common import (DATA_DIR, LABELS, MAX_LEN, MODEL_REVISION, PadCollator, SentenceDataset, aggregate_max,
                       best_f1_threshold, build_model, encode_split, encoding_fingerprint, load_tokenizer, prf,
                       ranking_metrics, read_jsonl, response_arrays)

ENTAILMENT, CONTRADICTION = 0, 2  # frozen-baseline cache order: entailment, neutral, contradiction


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="fine-tuned model dir, or a hub id for the untrained control")
    ap.add_argument("--revision", default=MODEL_REVISION, help="hub revision (hub ids only)")
    ap.add_argument("--head-init", choices=["nli", "random"], default="nli", help="hub ids only")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--val-dir", type=Path, help="validation eval dir holding thresholds.json (required for test)")
    ap.add_argument("--confirm-final-test", action="store_true")
    ap.add_argument("--compare", action="append", default=[], metavar="NAME=RESPONSE_SCORES.jsonl",
                    help="another system's response scores: {'response_id', 'scores': [conflict, baseless]}")
    ap.add_argument("--zero-shot-pairs", type=Path,
                    help="frozen-NLI pair cache (scripts/evaluate_nli_baseline.py output) to convert and compare")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--cpu", action="store_true", help="force CPU (local code-path tests only)")
    ap.add_argument("--max-responses", type=int, default=None, help="smoke tests only (validation)")
    return ap.parse_args()


def checkpoint_id(args):
    if Path(args.checkpoint).is_dir():
        return str(Path(args.checkpoint).resolve())
    return f"{args.checkpoint}@{args.revision}"


def load_model(args):
    from transformers import AutoModelForSequenceClassification

    if Path(args.checkpoint).is_dir():
        model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint)
        got = tuple(model.config.id2label[i] for i in range(model.config.num_labels))
        if got != LABELS:
            raise ValueError(f"Checkpoint labels {got} != {LABELS}")
        return model, {"checkpoint": checkpoint_id(args), "trained": True}
    model = build_model(args.checkpoint, args.revision, args.head_init)
    return model, {"checkpoint": checkpoint_id(args), "trained": False, "head_init": args.head_init}


@torch.inference_mode()
def predict(model, encoded, pad_id, batch, force_cpu=False):
    device = "cpu" if force_cpu else "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i].input_ids))  # fast; restored below
    ds, collate = SentenceDataset([encoded[i] for i in order]), PadCollator(pad_id)
    probs = []
    for start in range(0, len(ds), batch):
        b = collate([ds[i] for i in range(start, min(start + batch, len(ds)))])
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs = np.concatenate(probs)
    out = np.empty_like(probs)
    out[order] = probs
    return out


def zero_shot_pair_scores(path):
    """Frozen NLI cache -> response scores (agreed continuous definitions):
    conflict = max over sentences of max over evidence of P(contradiction)
    baseless = max over sentences of (1 - max over evidence of P(entailment))"""
    scores = {}
    for row in read_jsonl(path):
        claims = row["claims"]
        c = max(max(p[CONTRADICTION] for p in cl["pair_probabilities"]) for cl in claims)
        b = max(1 - max(p[ENTAILMENT] for p in cl["pair_probabilities"]) for cl in claims)
        scores[str(row["response_id"])] = [float(c), float(b)]
    return scores


def label_metrics(y, s, t):
    out = prf(y, (s >= t).astype(int))
    out.update(ranking_metrics(y, s))
    out["threshold"] = float(t)
    return out


def system_metrics(y, s, thr):
    per = {name: label_metrics(y[:, k], s[:, k], thr[k]) for k, name in enumerate(LABELS)}
    pred = np.stack([(s[:, k] >= thr[k]).astype(int) for k in range(2)], 1)
    return {"n": int(len(y)), "by_label": per,
            "macro_f1": float(np.mean([per[n]["f1"] for n in LABELS])),
            "mean_ap": float(np.nanmean([per[n]["average_precision"] for n in LABELS])),
            "exact_match_accuracy": float((pred == y).all(1).mean())}


def bootstrap(y, systems, thr, n_boot, seed):
    """Response-level bootstrap (resample responses). Returns 95% CIs per system and
    paired deltas (system - finetuned) for F1, AUROC and AP."""
    rng = np.random.default_rng(seed)
    keys = ("f1", "precision", "recall", "auroc", "average_precision")
    draws = {name: {lab: {k: [] for k in keys} for lab in LABELS} for name in systems}
    deltas = {name: {lab: {k: [] for k in ("f1", "auroc", "average_precision")} for lab in LABELS}
              for name in systems if name != "finetuned"}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        res = {}
        for name, s in systems.items():
            res[name] = {lab: label_metrics(y[idx, k], s[idx, k], thr[name][k]) for k, lab in enumerate(LABELS)}
            for lab in LABELS:
                for k in keys:
                    draws[name][lab][k].append(res[name][lab][k])
        for name in deltas:
            for lab in LABELS:
                for k in deltas[name][lab]:
                    deltas[name][lab][k].append(res[name][lab][k] - res["finetuned"][lab][k])

    def ci(v):
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]

    out = {"n_boot": n_boot, "unit": "response", "ci95": {}, "paired_delta_vs_finetuned": {}}
    for name in systems:
        out["ci95"][name] = {lab: {k: ci(draws[name][lab][k]) for k in keys} for lab in LABELS}
    for name in deltas:
        out["paired_delta_vs_finetuned"][name] = {
            lab: {k: {"ci95": ci(v), "p_le_0": float(np.mean(np.asarray(v)[np.isfinite(v)] <= 0))}
                  for k, v in deltas[name][lab].items()} for lab in LABELS}
    return out


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    if args.split == "test":
        if not args.confirm_final_test:
            raise SystemExit("Refusing to touch the test split without --confirm-final-test "
                             "(only after model selection and thresholds are final).")
        if not args.val_dir or not (args.val_dir / "thresholds.json").exists():
            raise SystemExit("Test evaluation needs --val-dir containing validation thresholds.json.")
        if args.max_responses:
            raise SystemExit("--max-responses is not allowed on the test split.")
        # Validate threshold provenance BEFORE any test data is read.
        saved = json.loads((args.val_dir / "thresholds.json").read_text())
        if saved.get("tuned_on") != "val" or saved.get("subset"):
            raise SystemExit("thresholds.json must come from a full (non-subset) validation run")
        if saved["model"]["checkpoint"] != checkpoint_id(args):
            raise SystemExit(f"Threshold provenance {saved['model']['checkpoint']} != {checkpoint_id(args)}")
        wanted = {"finetuned", *(c.split("=", 1)[0] for c in args.compare)}
        if args.zero_shot_pairs:
            wanted.add("zero_shot_pairs")
        missing = wanted - set(saved["thresholds"])
        if missing:
            raise SystemExit(f"No validation thresholds for: {sorted(missing)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer()
    records, enc = encode_split(args.split, tok, args.data_dir, args.max_len)
    if args.max_responses:
        records = records[:args.max_responses]
        keep = {str(r["id"]) for r in records}
        enc = [e for e in enc if e.response_id in keep]

    model, provenance = load_model(args)
    probs = predict(model, enc, tok.pad_token_id, args.batch, args.cpu)
    write_jsonl(args.output_dir / "sentence_scores.jsonl", [
        {"response_id": e.response_id, "sentence_idx": e.sentence_idx, "probs": [float(p[0]), float(p[1])],
         "labels": e.labels, "overflow": e.overflow, "n_tokens": e.n_tokens} for e, p in zip(enc, probs)])

    ids, y, s = response_arrays(records, aggregate_max(enc, probs))
    systems = {"finetuned": s}
    for spec in args.compare:
        name, path = spec.split("=", 1)
        other = {str(r["response_id"]): r["scores"] for r in read_jsonl(path)}
        systems[name] = np.array([other[i] for i in ids], dtype=float)  # KeyError if coverage differs
    if args.zero_shot_pairs:
        zs = zero_shot_pair_scores(args.zero_shot_pairs)
        systems["zero_shot_pairs"] = np.array([zs[i] for i in ids], dtype=float)
        write_jsonl(args.output_dir / "zero_shot_pairs_response_scores.jsonl",
                    [{"response_id": i, "scores": zs[i]} for i in ids])

    # thresholds: tuned on validation, reused on test
    if args.split == "val":
        thr = {name: [best_f1_threshold(y[:, k], sc[:, k])[0] for k in range(2)] for name, sc in systems.items()}
        (args.output_dir / "thresholds.json").write_text(json.dumps({
            "tuned_on": "val", "rule": "score >= threshold, max F1 per label, ties -> higher threshold",
            "n_responses": len(ids), "subset": bool(args.max_responses), "model": provenance,
            "thresholds": thr}, indent=2) + "\n")
    else:
        thr = {name: saved["thresholds"][name] for name in systems}  # validated before data loading

    s_t = thr["finetuned"]
    write_jsonl(args.output_dir / "response_scores.jsonl",
                [{"response_id": i, "scores": sc.tolist(), "labels": lab.tolist()} for i, sc, lab in zip(ids, s, y)])
    write_jsonl(args.output_dir / "predictions.jsonl",
                [{"response_id": i, "predicted_labels": [int(sc[0] >= s_t[0]), int(sc[1] >= s_t[1])]} for i, sc in zip(ids, s)])

    sent_y = np.array([e.labels for e in enc])
    overflow_ids = {e.response_id for e in enc if e.overflow}
    no_ovf = np.array([i not in overflow_ids for i in ids])
    metrics = {
        "split": args.split, "model": provenance, "n_responses": len(ids), "n_sentences": len(enc),
        "subset_smoke_test": bool(args.max_responses),
        "thresholds_source": "tuned on this validation set" if args.split == "val" else str(args.val_dir / "thresholds.json"),
        "encoding_fingerprint": encoding_fingerprint(enc),
        "response_level": {name: system_metrics(y, sc, thr[name]) for name, sc in systems.items()},
        "sentence_level_finetuned": {lab: label_metrics(sent_y[:, k], probs[:, k], s_t[k]) for k, lab in enumerate(LABELS)},
        "sensitivity_no_overflow_responses": {"n": int(no_ovf.sum()),
                                              "finetuned": system_metrics(y[no_ovf], s[no_ovf], s_t)},
        "bootstrap": bootstrap(y, systems, thr, args.bootstrap, args.seed) if args.bootstrap else None,
    }
    if args.split == "val":
        metrics["note"] = "Validation F1 uses thresholds tuned on validation itself (optimistic); AUROC/AP are threshold-free."
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"{args.split}: {len(ids)} responses, {len(enc)} sentences")
    for name, m in metrics["response_level"].items():
        print(f"== {name}: macro-F1 {m['macro_f1']:.4f} | mean AP {m['mean_ap']:.4f} | exact match {m['exact_match_accuracy']:.4f}")
        for lab in LABELS:
            x = m["by_label"][lab]
            print(f"   {lab:16s} P={x['precision']:.4f} R={x['recall']:.4f} F1={x['f1']:.4f} "
                  f"AUROC={x['auroc']:.4f} AP={x['average_precision']:.4f} t={x['threshold']:.4f} support={x['support']}")
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
