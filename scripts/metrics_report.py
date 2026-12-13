"""Generate RAGTruth QA metrics from saved predictions.

Omit --split to regenerate the original validation milestone and figures.
Pass --split val or --split test for the frozen NLI comparison.

Optional response-level baseline prediction files (one JSONL record per QA response):
    python scripts/metrics_report.py \
      --model majority=results/majority/val_predictions.jsonl \
      --model length_logistic=results/length_logistic/val_predictions.jsonl

Each external JSONL line: {"response_id":"11868", "predicted_labels":[0,0]}
(use original response IDs; the source of truth is qa_val.jsonl).

"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from aggregate_nli_baseline import classify_claim
from nli_data import (
    DATA_DIR, LABELS, LENGTH_CUTS, MAX_LENGTH, RESPONSE_DIR, SENTENCE_DIR, SENTENCE_PAIRS, SPLIT_SIZES,
    check_ids, labels_ok, load_predictions, load_qa, load_unique, or_labels, sentence_labels,
)
from sentence_length_logistic_baseline import BINS, length_bins
from tune_nli_thresholds import load_thresholds, response_scores, sentence_decisions, sentence_maxima

METHODS = ("max_score", "support_first")
LR_DIR = Path("results/sentence_length_logistic")
TABLE_METRICS = ("precision", "recall", "f1", "roc_auc", "average_precision")


def scores(truth, pred):
    if len(truth) != len(pred):
        raise ValueError("Mismatched truth/prediction lengths")
    if not truth:
        return {"n": 0, "macro_f1": None, "weighted_f1": None, "micro_f1": None,
                "exact_match_accuracy": None, "by_label": {}}
    by = {}
    tot_tp = tot_fp = tot_fn = 0
    for k, label in enumerate(LABELS):
        tp = sum(t[k] == 1 and p[k] == 1 for t, p in zip(truth, pred))
        fp = sum(t[k] == 0 and p[k] == 1 for t, p in zip(truth, pred))
        fn = sum(t[k] == 1 and p[k] == 0 for t, p in zip(truth, pred))
        tn = len(truth) - tp - fp - fn
        tot_tp += tp; tot_fp += fp; tot_fn += fn
        by[label] = {"precision": tp / (tp + fp) if tp + fp else 0.0,
                     "recall": tp / (tp + fn) if tp + fn else 0.0,
                     "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                     "support": tp + fn, "predicted_positives": tp + fp,
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    support = sum(v["support"] for v in by.values())
    return {"n": len(truth), "by_label": by,
            "macro_f1": sum(v["f1"] for v in by.values()) / 2,
            "weighted_f1": sum(v["f1"] * v["support"] for v in by.values()) / support if support else 0.0,
            "micro_f1": 2 * tot_tp / (2 * tot_tp + tot_fp + tot_fn) if 2 * tot_tp + tot_fp + tot_fn else 0.0,
            "exact_match_accuracy": sum(t == p for t, p in zip(truth, pred)) / len(truth)}


def plot_by_length(model, groups, folder):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True, constrained_layout=True)
    x = np.arange(3)
    for ax, metric in zip(axes, ("precision", "recall", "f1")):
        for j, name in enumerate(LABELS):
            values = [groups[b]["by_label"].get(name, {}).get(metric, np.nan) for b in BINS]
            values = [np.nan if x is None else x for x in values]
            ax.bar(x + (j - 0.5) * 0.32, values, width=0.32,
                   label=name.replace("_", " "))
        ax.set_title(metric.title())
        ax.set_xticks(x, [f"{b}\n(n={groups[b]['n']})" for b in BINS])
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.15)
    axes[0].set_ylabel("Score (0–1)")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{model}: validation metrics by response length", fontsize=12)
    fig.savefig(folder / f"{model}_length_metrics.png", dpi=180)
    plt.close(fig)


def plot_bias(actual, baseline_rates, folder):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
    x = np.arange(3)
    for i, (ax, label) in enumerate(zip(axes, LABELS)):
        y = [actual[b][label] for b in BINS]
        ax.plot(x, y, marker="o", linewidth=2, label="Actual positive rate")
        for name, rates in baseline_rates.items():
            z = [rates[b][label] for b in BINS]
            ax.plot(x, z, marker="s", linestyle="--", label=f"{name}: predicted positive rate")
        ax.set_title(label.replace("_", " "))
        ax.set_xticks(x, [f"{b}\n(n={actual[b]['n']})" for b in BINS])
        ax.set_ylim(0, min(1.0, max(0.15, max(y + [v for rr in baseline_rates.values() for v in [rr[b][label] for b in BINS]]) * 1.2)))
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Proportion of responses")
    axes[-1].legend(fontsize=7, loc="best")
    fig.suptitle("Validation: hallucination prevalence vs. answer length")
    fig.savefig(folder / "length_bias.png", dpi=180)
    plt.close(fig)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def ranking_metrics(truth, continuous):
    rankings = {}
    for j, label in enumerate(LABELS):
        target, score = truth[:, j], continuous[:, j]
        rankings[label] = {
            "roc_auc": float(roc_auc_score(target, score)) if len(np.unique(target)) == 2 else None,
            "average_precision": float(average_precision_score(target, score)) if target.any() else None,
        }
    return rankings


def length_breakdown(truth, predictions, lengths):
    output = {}
    for k, name in enumerate(BINS):
        mask = lengths == k
        group = scores(truth[mask].tolist(), predictions[mask].tolist())
        n = group["n"]
        output[name] = {"n": n, "by_label": {}}
        for label in LABELS:
            stats = group["by_label"].get(label, {})
            support, flagged = stats.get("support", 0), stats.get("predicted_positives", 0)
            output[name]["by_label"][label] = {
                "ground_truth_positive_rate": support / n if n else None,
                "predicted_positive_rate": flagged / n if n else None,
                "recall": stats["recall"] if support else None,
                "precision": stats["precision"] if flagged else None,
                "f1": stats["f1"] if support or flagged else None,
            }
    return output


def evaluate_methods(truth, lengths, methods, continuous):
    rankings = ranking_metrics(truth, continuous)
    output = {}
    for name, (rule, predicted) in methods.items():
        binary = np.asarray(predicted)
        overall = scores(truth.tolist(), binary.tolist())
        for label in LABELS:
            overall["by_label"][label].update(rankings[label])
        output[name] = {"rule": rule, "overall": overall, "by_length": length_breakdown(truth, binary, lengths)}
    return output


def write_frozen_report(directory, split, report):
    (directory / f"{split}_evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rows = [
        {"method": method, "length_bin": name, "n": group["n"], "label": label, **stats}
        for method, result in report["methods"].items()
        for name, group in result["by_length"].items()
        for label, stats in group["by_label"].items()
    ]
    write_csv(directory / f"{split}_length_bins.csv", rows, list(rows[0]))


def load_lr_comparison(path, split, reference):
    report = json.loads(path.read_text(encoding="utf-8"))
    if split not in report["label_rate_by_length_bin"]:
        return {}
    groups = report["label_rate_by_length_bin"][split]
    if report["length_bin_cutoffs_tokens"] != list(LENGTH_CUTS) or any(
        groups[name]["n"] != group["n"]
        or any(abs(groups[name][label] - group["by_label"][label]["ground_truth_positive_rate"]) > 0.000051
               for label in LABELS)
        for name, group in reference["by_length"].items()
    ):
        raise ValueError(f"{path}: LR metrics do not match the {split} QA split and length bins")
    models = {}
    for method in ("response_lr", "sentence_lr"):
        metrics = report["models"][method]
        if any(metrics["val"][label]["threshold"] != metrics[split][label]["threshold"]
               for label in LABELS):
            raise ValueError(f"{path}: {method} thresholds differ from validation")
        thresholds = ", ".join(f"{metrics['val'][label]['threshold']:.4f}" for label in LABELS)
        models[method] = (f"{thresholds} (conflict, baseless)", {
            "macro_f1": metrics[split]["macro_f1"],
            "by_label": {label: metrics[split][label] for label in LABELS},
        })
    return models


def write_comparison(path, models, split, n):
    header = ["Method", "Decision rule", "Macro-F1"]
    header += [
        f"{label} {metric}"
        for label in ("Conflict", "Baseless")
        for metric in ("P", "R", "F1", "AUROC", "AP")
    ]
    lines = [f"# Frozen NLI comparison on QA {'validation' if split == 'val' else 'test'} ({n} responses)", "",
             "| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for method, (rule, metrics) in models.items():
        values = [metrics["macro_f1"]] if metrics else [None]
        values += [metrics["by_label"][label][key] if metrics else None for label in LABELS for key in TABLE_METRICS]
        cells = [method, rule, *(f"{value:.4f}" if value is not None else "—" for value in values)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "Tuned rules use thresholds selected on QA validation. Flag-all uses constant ranking scores.",
                  "Sentence NLI uses heuristic ranking scores. They are uncalibrated and do not reproduce support-first decisions."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def frozen_report(args):
    split = args.split
    full = load_qa(args.data_dir / f"qa_{split}.jsonl", split)
    source = load_qa(args.data_dir / f"qa_{split}_sentences.jsonl", split, sentence_level=True)
    check_ids(source, full, "Sentence QA source")
    for rid, row in source.items():
        if any(row[key] != full[rid][key] for key in ("labels", "context", "output")):
            raise ValueError(f"Sentence/full QA source mismatch for {rid}")
    configs = {
        "sentence": load_thresholds(args.nli_dir, "sentence"),
        "response": load_thresholds(args.response_nli_dir, "response"),
    }
    sentence_raw = load_predictions(args.nli_dir / f"{split}_predictions.jsonl", source, sentence_level=True)
    response_raw = load_predictions(args.response_nli_dir / f"{split}_predictions.jsonl", full)
    ids = list(full)
    truth = np.array([full[rid]["labels"] for rid in ids])
    lengths = length_bins(np.array([full[rid]["response_tokens"] for rid in ids]), LENGTH_CUTS)
    maxima = {rid: sentence_maxima(sentence_raw[rid]) for rid in ids}
    sentence_rankings = np.array([[max(c for _, c in maxima[rid]), 1 - min(e for e, _ in maxima[rid])] for rid in ids])
    response_rankings = np.array([response_scores(response_raw[rid]) for rid in ids])

    t_e = configs["sentence"]["thresholds"]["entailment"]
    t_c = configs["sentence"]["thresholds"]["contradiction"]
    selected_claims = {rid: sentence_decisions(maxima[rid], "support_first", t_e, t_c) for rid in ids}
    selected_sentence = [or_labels(selected_claims[rid]) for rid in ids]
    sentence_methods = {
        "Sentence NLI support-first tuned": (f"entailment {t_e:g}, contradiction {t_c:g}", selected_sentence),
    }
    for method in METHODS:
        sentence_methods[f"Sentence NLI {method.replace('_', ' ')} 0.5"] = (
            "entailment 0.5, contradiction 0.5",
            [or_labels(sentence_decisions(maxima[rid], method, 0.5, 0.5)) for rid in ids],
        )
    conflict, baseless = (configs["response"]["thresholds"][label] for label in LABELS)
    selected_response = (response_rankings >= [conflict, baseless]).astype(int).tolist()
    response_methods = {
        "Response NLI thresholds": (f"conflict {conflict:.6g}, baseless {baseless:.6g}", selected_response),
        "Response NLI argmax": ("NLI argmax", [response_raw[rid]["predicted_labels"] for rid in ids]),
    }
    sentence_metrics = evaluate_methods(truth, lengths, sentence_methods, sentence_rankings)
    response_metrics = evaluate_methods(truth, lengths, response_methods, response_rankings)
    constant = np.ones_like(truth)
    flag_all = evaluate_methods(truth, lengths, {"Flag-all": ("Always positive", constant)}, constant)["Flag-all"]

    comparison = {"Flag-all": (flag_all["rule"], flag_all["overall"])}
    lr_path = args.lr_metrics or LR_DIR / "metrics.json"
    lr_models = load_lr_comparison(lr_path, split, flag_all) if args.lr_metrics or lr_path.is_file() else {}
    if lr_models:
        comparison.update({"Response length LR": lr_models["response_lr"], "Sentence length LR": lr_models["sentence_lr"]})
    else:
        comparison.update({label: ("Saved LR metrics unavailable", None)
                           for label in ("Response length LR", "Sentence length LR")})
        print(f"LR comparison rows pending: no saved {split} results in {lr_path}")
    comparison.update({method: (results["rule"], results["overall"])
                       for method, results in (sentence_metrics | response_metrics).items()})

    metadata = {"split": split, "n": len(ids), "label_order": LABELS, "length_bin_cutoffs_tokens": LENGTH_CUTS}
    write_frozen_report(args.nli_dir, split, {
        **metadata, "n_sentence_pairs": SENTENCE_PAIRS[split], "validation_selection": configs["sentence"],
        "ranking_scores": {"evident_conflict": "max_s C_s", "baseless_info": "max_s (1 - E_s)"},
        "ranking_limitation": "Heuristic and uncalibrated. The scores do not reproduce support-first binary decisions.",
        "methods": {**sentence_metrics, "Flag-all": flag_all},
    })
    n_truncated = sum(row["paired_tokens"]["nli_deberta"] > MAX_LENGTH for row in full.values())
    write_frozen_report(args.response_nli_dir, split, {
        **metadata, "max_input_length": MAX_LENGTH, "truncated_count": n_truncated,
        "truncated_fraction": n_truncated / len(ids), "validation_selection": configs["response"],
        "ranking_scores": {"evident_conflict": "P(contradiction)", "baseless_info": "P(neutral)"},
        "methods": response_metrics,
    })
    table = args.nli_dir / f"{split}_comparison.md"
    write_comparison(table, comparison, split, len(ids))

    if args.error_examples:
        from nli_error_examples import write_error_examples

        write_error_examples(
            args, full, source, sentence_raw, response_raw, maxima, selected_claims,
            sentence_rankings, response_rankings, selected_sentence,
            selected_response, lr_path.parent / "test_predictions.jsonl",
        )
    print(f"{split}: {len(ids)} responses, {SENTENCE_PAIRS[split]:,} sentence pairs, {n_truncated} truncated full pairs")
    print(f"Saved comparison to {table}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("data/processed/qa_val_sentences.jsonl"))
    ap.add_argument("--full", type=Path, default=Path("data/processed/qa_val.jsonl"))
    ap.add_argument("--audit", type=Path, default=Path("data/processed/audit_report.json"))
    ap.add_argument("--nli", type=Path, default=Path("results/nli_baseline/val_predictions.jsonl"))
    ap.add_argument("--model", action="append", default=[], metavar="NAME=FILE", help="Other response-level baseline JSONL")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=Path("results/milestone"))
    ap.add_argument("--split", choices=SPLIT_SIZES, help="Generate the frozen NLI comparison for this split")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--nli-dir", type=Path, default=SENTENCE_DIR)
    ap.add_argument("--response-nli-dir", type=Path, default=RESPONSE_DIR)
    ap.add_argument("--lr-metrics", type=Path, help="Saved teammate comparison metrics.json")
    ap.add_argument("--error-examples", action="store_true", help="Include a small qualitative test error review")
    ap.add_argument("--lr-predictions", type=Path, help="Optional test LR JSONL for short cases, defaults to saved sentence LR")
    args = ap.parse_args()
    if args.error_examples and args.split != "test":
        ap.error("--error-examples requires --split test")
    if args.split:
        frozen_report(args)
        return
    if not 0 <= args.threshold <= 1:
        ap.error("Threshold must lie in [0,1]")

    import matplotlib
    matplotlib.use("Agg")

    args.out.mkdir(parents=True, exist_ok=True)
    figs = args.out / "figures"; figs.mkdir(exist_ok=True)

    src = load_unique(args.source, "id")
    full = load_unique(args.full, "id")
    if src.keys() != full.keys():
        raise ValueError("Full-context and sentence-level validation response IDs differ")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    low, high = audit["qa_length_group_cutoffs_from_train"]
    if low > high:
        raise ValueError("Invalid response-length cutoffs")
    def bin_for(rid):
        n = full[rid]["response_tokens"]
        return "short" if n <= low else ("medium" if n <= high else "long")
    truth = {}
    for rid, r in full.items():
        if not labels_ok(r["labels"]) or r["labels"] != src[rid]["labels"]:
            raise ValueError(f"Incorrect source truth labels for {rid}")
        truth[rid] = r["labels"]

    raw_nli = load_unique(args.nli, "response_id")
    if set(raw_nli) != set(src):
        raise ValueError(f"NLI predictions incomplete: {len(raw_nli)}/{len(src)}. Full validation required for milestone.")
    models = {}
    nli_sentence = {}
    for method in METHODS:
        pred_r, true_s, pred_s = {}, [], []
        for rid, r in raw_nli.items():
            s = src[rid]
            if r["true_response_labels"] != truth[rid]:
                raise ValueError(f"Response truth mismatch for {rid}")
            if len(r["claims"]) != len(s["response_sentences"]):
                raise ValueError(f"Sentence count mismatch for {rid}")
            if r["n_evidence_sentences"] != len(s["evidence_sentences"]):
                raise ValueError(f"Evidence count mismatch for {rid}")
            sent_preds = []
            sent_truths = []
            for j, c in enumerate(r["claims"]):
                if c["sentence_idx"] != j or len(c["pair_probabilities"]) != r["n_evidence_sentences"]:
                    raise ValueError(f"Pair alignment mismatch for {rid}:{j}")
                label = sentence_labels(s["response_sentences"][j])
                if label != c["true_sentence_labels"]:
                    raise ValueError(f"Sentence label mismatch for {rid}:{j}")
                prediction = classify_claim(c["pair_probabilities"], method, args.threshold)
                sent_truths.append(label); sent_preds.append(prediction)
                true_s.append(label); pred_s.append(prediction)
            if or_labels(sent_truths) != truth[rid]:
                raise ValueError(f"OR truth reconstruction failed for {rid}")
            pred_r[rid] = or_labels(sent_preds)
        name = f"nli_{method}"
        models[name] = pred_r
        nli_sentence[name] = scores(true_s, pred_s)

    for item in args.model:
        if "=" not in item:
            ap.error("--model format: name=path.jsonl")
        name, path = item.split("=", 1)
        if not name or name in models or "/" in name or "\\" in name or ".." in name:
            ap.error(f"Invalid/duplicate model name: {name}")
        rows = load_unique(Path(path), "response_id")
        if set(rows) != set(src):
            raise ValueError(f"External model {name}: response IDs must match entire validation set ({len(rows)}/{len(src)})")
        preds = {}
        for rid, row in rows.items():
            p = row.get("predicted_labels")
            if not labels_ok(p):
                raise ValueError(f"Invalid predicted_labels for {name} response {rid}: {p}")
            preds[rid] = p
        models[name] = preds

    ids = list(src)
    all_true = [truth[rid] for rid in ids]
    actual_rates = {}
    for b in BINS:
        b_ids = [rid for rid in ids if bin_for(rid) == b]
        actual_rates[b] = {"n": len(b_ids), **{label: (sum(truth[rid][k] for rid in b_ids) / len(b_ids) if b_ids else 0.0) for k, label in enumerate(LABELS)}}

    report = {"split": "validation", "threshold": args.threshold,
              "threshold_tuned": False, "length_definition": "standard_deberta response_tokens (from qa_val.jsonl)",
              "length_cutoffs_train_derived": {"short_max": low, "medium_max": high},
              "weighted_f1_definition": "Support-weighted average of two positive-class per-label F1 scores; multilabel samples can contribute to both supports.",
              "actual_positive_rate_by_length": actual_rates, "models": {}}
    err_rows, summary_rows = [], []
    pred_rates_by_model = {}
    for name, predictions in models.items():
        pred = [predictions[rid] for rid in ids]
        overall = scores(all_true, pred)
        per_length = {}
        p_rates = {}
        for b in BINS:
            b_ids = [rid for rid in ids if bin_for(rid) == b]
            per_length[b] = scores([truth[rid] for rid in b_ids], [predictions[rid] for rid in b_ids])
            p_rates[b] = {label: (sum(predictions[rid][k] for rid in b_ids) / len(b_ids) if b_ids else 0.0) for k, label in enumerate(LABELS)}
        pred_rates_by_model[name] = p_rates
        report["models"][name] = {"overall": overall, "by_length": per_length,
                                  "predicted_positive_rate_by_length": p_rates}
        if name in nli_sentence:
            report["models"][name]["sentence_level"] = nli_sentence[name]
        plot_by_length(name, per_length, figs)
        for rid in ids:
            t, p = truth[rid], predictions[rid]
            mismatches = [(LABELS[j], "FP" if p[j] else "FN") for j in range(2) if t[j] != p[j]]
            if mismatches or t == [1, 1]:
                for label, error in (mismatches or [("both_positive", "both_true")]):
                    err_rows.append({"model": name, "response_id": rid, "answer_length_bin": bin_for(rid),
                                     "answer_tokens": full[rid]["response_tokens"],
                                     "error_label": label, "error_type": error,
                                     "both_true": int(t == [1, 1]), "true_labels": str(t), "predicted_labels": str(p),
                                     "query": src[rid]["query"][:240], "response_excerpt": src[rid]["output"][:500],
                                     "evidence_excerpt": src[rid]["context"][:300]})
        summary_rows.append({"model": name, "n": overall["n"], "macro_f1": overall["macro_f1"],
                             "weighted_f1": overall["weighted_f1"], "micro_f1": overall["micro_f1"],
                             "exact_match": overall["exact_match_accuracy"],
                             **{f"{label}_{metric}": overall["by_label"][label][metric] for label in LABELS for metric in ("precision", "recall", "f1")}})

    write_csv(args.out / "metrics_summary.csv", summary_rows, list(summary_rows[0]))
    write_csv(args.out / "error_cases.csv", err_rows,
              ["model", "response_id", "answer_length_bin", "answer_tokens", "error_label", "error_type", "both_true", "true_labels", "predicted_labels", "query", "response_excerpt", "evidence_excerpt"])
    # Compare all models in a separate plot; prominently includes length-only logistic if supplied.
    plot_bias(actual_rates, pred_rates_by_model, figs)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Validation: {len(ids)} responses | train-derived token cutoffs: short <= {low}, medium <= {high}, long > {high}")
    for row in summary_rows:
        print(f"{row['model']:23s} macro-F1={row['macro_f1']:.4f} weighted-F1={row['weighted_f1']:.4f} "
              f"conflict F1={row['evident_conflict_f1']:.4f} baseless F1={row['baseless_info_f1']:.4f}")
    print(f"Saved metrics, figures, and reviewable error cases in {args.out}")
    if not any("logistic" in name for name in models):
        print("NOTE: length-only logistic predictions not supplied; length-bias plot currently shows NLI predictions only.")


if __name__ == "__main__":
    main()
