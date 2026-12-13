"""Sentence-level length-only logistic regression baseline, with threshold tuning.

Run from the repository root (after scripts/prepare_sentences.py):
    python scripts/sentence_length_logistic_baseline.py            # validation only
    python scripts/sentence_length_logistic_baseline.py --test     # also final test eval

What it does
  1. Each RESPONSE SENTENCE is one training example. Feature: log(1 + sentence
     tokens). Sentence labels are derived from span overlaps exactly as in
     aggregate_nli_baseline.py (a sentence is positive for a label if it overlaps
     an original span mapped to that label).
  2. One logistic regression per label (class_weight="balanced"), fit on train only.
  3. Response score = max over its sentences' probabilities (soft logical OR).
     The response-level length-only LR (one feature: response_tokens) is also
     scored, so both versions are reported side by side.
  4. Threshold per label is chosen on VALIDATION to maximize F1, then frozen.
  5. Reports P/R/F1 at the tuned threshold and at 0.5, ROC-AUC, average
     precision, the flag-all baseline, and results by length bin
     (train-derived cutoffs, same as preprocess.py / metrics_report.py).

Outputs: results/sentence_length_logistic/
  {val,test}_predictions.jsonl  {"response_id", "predicted_labels", "scores"}
  metrics.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

LABELS = ("evident_conflict", "baseless_info")
DATA = Path("data/processed")
BINS = ("short", "medium", "long")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sentence_labels(sentence):
    return [int(any(s.get("consistent_processed_label") == lab for s in sentence["span_overlaps"]))
            for lab in LABELS]


def sentence_table(rows):
    """Flatten to (response index, feature, labels) per response sentence."""
    owner, x, y = [], [], []
    for i, r in enumerate(rows):
        for s in r["response_sentences"]:
            owner.append(i)
            x.append([math.log1p(s["n_tokens"])])
            y.append(sentence_labels(s))
    return np.array(owner), np.array(x), np.array(y)


def response_scores(model, owner, x, n_responses):
    p = model.predict_proba(x)[:, 1]
    out = np.zeros(n_responses)
    np.maximum.at(out, owner, p)
    return out


def tune_threshold(y, score):
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def prf(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "support": int(y.sum()), "predicted_positives": int(pred.sum()),
            "predicted_positive_rate": round(float(pred.mean()), 4) if len(pred) else None}


def evaluate(y, score, threshold):
    out = {"threshold": round(threshold, 4), **prf(y, (score >= threshold).astype(int)),
           "at_0.5": prf(y, (score >= 0.5).astype(int))}
    both = len(set(y.tolist())) == 2
    out["roc_auc"] = round(float(roc_auc_score(y, score)), 4) if both else None
    out["average_precision"] = round(float(average_precision_score(y, score)), 4) if both else None
    return out


def flag_all(y):
    p = float(y.mean())
    return {"precision": round(p, 4), "recall": 1.0, "f1": round(2 * p / (1 + p), 4) if p else 0.0,
            "average_precision": round(p, 4)}


def length_bins(tokens, cuts):
    return np.where(tokens <= cuts[0], 0, np.where(tokens <= cuts[1], 1, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="also evaluate on the held-out test set")
    ap.add_argument("--output-dir", type=Path, default=Path("results/sentence_length_logistic"))
    args = ap.parse_args()

    splits = ["train", "val"] + (["test"] if args.test else [])
    data = {s: read_jsonl(DATA / f"qa_{s}_sentences.jsonl") for s in splits}
    full = {s: {str(r["id"]): r for r in read_jsonl(DATA / f"qa_{s}.jsonl")} for s in splits}
    for s in splits:  # attach response length from the full-context files
        for r in data[s]:
            r["response_tokens"] = full[s][str(r["id"])]["response_tokens"]

    y = {s: np.array([r["labels"] for r in data[s]]) for s in splits}
    resp_len = {s: np.array([r["response_tokens"] for r in data[s]]) for s in splits}
    sent = {s: sentence_table(data[s]) for s in splits}
    cuts = np.percentile(resp_len["train"], [33.33, 66.67])  # same rule as preprocess.py

    report = {"length_bin_cutoffs_tokens": [float(c) for c in cuts],
              "label_rate_by_length_bin": {}, "models": {}}

    # Dataset statistic: positive-label rate per length bin (both labels)
    for s in splits:
        b = length_bins(resp_len[s], cuts)
        report["label_rate_by_length_bin"][s] = {
            BINS[k]: {"n": int((b == k).sum()),
                      **{lab: round(float(y[s][b == k, j].mean()), 4) for j, lab in enumerate(LABELS)}}
            for k in range(3)}

    scores = {"sentence_lr": {s: np.zeros((len(data[s]), 2)) for s in splits},
              "response_lr": {s: np.zeros((len(data[s]), 2)) for s in splits}}
    for j in range(2):
        owner, x, ys = sent["train"]
        m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(x, ys[:, j])
        mr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
            np.log1p(resp_len["train"])[:, None], y["train"][:, j])
        for s in splits:
            o, xs, _ = sent[s]
            scores["sentence_lr"][s][:, j] = response_scores(m, o, xs, len(data[s]))
            scores["response_lr"][s][:, j] = mr.predict_proba(np.log1p(resp_len[s])[:, None])[:, 1]

    for name, sc in scores.items():
        res = {}
        thresholds = [tune_threshold(y["val"][:, j], sc["val"][:, j]) for j in range(2)]
        for s in splits[1:]:
            b = length_bins(resp_len[s], cuts)
            res[s] = {}
            for j, lab in enumerate(LABELS):
                r = evaluate(y[s][:, j], sc[s][:, j], thresholds[j])
                r["by_length_bin"] = {BINS[k]: evaluate(y[s][b == k, j], sc[s][b == k, j], thresholds[j])
                                      for k in range(3)}
                res[s][lab] = r
            res[s]["macro_f1"] = round(np.mean([res[s][lab]["f1"] for lab in LABELS]), 4)
        report["models"][name] = res

        args.output_dir.mkdir(parents=True, exist_ok=True)
        if name == "sentence_lr":
            for s in splits[1:]:
                with (args.output_dir / f"{s}_predictions.jsonl").open("w", encoding="utf-8") as f:
                    for i, r in enumerate(data[s]):
                        f.write(json.dumps({
                            "response_id": str(r["id"]),
                            "predicted_labels": [int(sc[s][i, j] >= thresholds[j]) for j in range(2)],
                            "scores": [round(float(v), 6) for v in sc[s][i]]}) + "\n")

    report["models"]["flag_all"] = {s: {lab: flag_all(y[s][:, j]) for j, lab in enumerate(LABELS)}
                                    for s in splits[1:]}
    for s in splits[1:]:
        report["models"]["flag_all"][s]["macro_f1"] = round(
            np.mean([report["models"]["flag_all"][s][lab]["f1"] for lab in LABELS]), 4)

    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # ---- console summary ----
    print("Length-bin cutoffs (train):", [round(float(c), 1) for c in cuts])
    for s, d in report["label_rate_by_length_bin"].items():
        print(f"  {s:5s} " + "  ".join(f"{k}: n={v['n']} conflict={v['evident_conflict']:.3f} "
                                       f"baseless={v['baseless_info']:.3f}" for k, v in d.items()))
    for s in splits[1:]:
        print(f"\n=== {s} ===")
        print(f"{'model':12s} {'label':17s} {'thr':>6s} {'P':>6s} {'R':>6s} {'F1':>6s} {'AUC':>6s} {'AP':>6s}")
        for name in ("flag_all", "response_lr", "sentence_lr"):
            for lab in LABELS:
                r = report["models"][name][s][lab]
                fmt = lambda v: f"{v:6.3f}" if isinstance(v, (int, float)) else f"{'-':>6s}"
                print(f"{name:12s} {lab:17s} {fmt(r.get('threshold'))} {fmt(r['precision'])} "
                      f"{fmt(r['recall'])} {fmt(r['f1'])} {fmt(r.get('roc_auc'))} {fmt(r.get('average_precision'))}")
            print(f"{name:12s} macro-F1 = {report['models'][name][s]['macro_f1']:.3f}")
    print(f"\nSaved to {args.output_dir}/")


if __name__ == "__main__":
    main()
