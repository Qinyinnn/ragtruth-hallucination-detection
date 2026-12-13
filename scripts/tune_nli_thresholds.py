"""Select frozen NLI thresholds using only saved QA validation probabilities."""
import argparse
import json
from itertools import product
from pathlib import Path

from sklearn.metrics import f1_score

from aggregate_nli_baseline import classify_scores, max_pair_scores
from nli_data import (
    DATA_DIR, LABELS, MODEL_ID, MODEL_REVISION, NLI_LABELS, RESPONSE_DIR, SENTENCE_DIR,
    SPLIT_SIZES, load_predictions, load_qa, or_labels,
)
from sentence_length_logistic_baseline import tune_threshold

SENTENCE_GRID = tuple(i / 100 for i in range(5, 100, 5))
SENTENCE_CANDIDATE = (0.10, 0.25)
THRESHOLD_KEYS = {"sentence": ("entailment", "contradiction"), "response": LABELS}


def validation_config(variant):
    return {
        "selected_on": "val",
        "validation_responses": SPLIT_SIZES["val"],
        "objective": "response_macro_f1",
        "variant": variant,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "nli_label_order": list(NLI_LABELS),
    }


def load_thresholds(directory, variant):
    path = directory / "validation_thresholds.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if any(config.get(key) != value for key, value in validation_config(variant).items()):
        raise ValueError(f"{path}: expected validation-selected thresholds for {variant} NLI")
    thresholds = config["thresholds"]
    if set(thresholds) != set(THRESHOLD_KEYS[variant]) or any(
        type(t) not in (int, float) or not 0 <= t <= 1 for t in thresholds.values()
    ):
        raise ValueError(f"{path}: invalid thresholds")
    return config


def sentence_maxima(row):
    return [max_pair_scores(claim["pair_probabilities"]) for claim in row["claims"]]


def sentence_decisions(maxima, method, t_e, t_c):
    return [classify_scores(e, c, method, t_e, t_c) for e, c in maxima]


def response_scores(row):
    probabilities = row["nli_probabilities"]
    return [probabilities["contradiction"], probabilities["neutral"]]


def tune_sentence(truth, rows):
    maxima = [sentence_maxima(row) for row in rows]

    def macro_f1(t_e, t_c):
        predictions = [or_labels(sentence_decisions(values, "support_first", t_e, t_c)) for values in maxima]
        return float(f1_score(truth, predictions, average="macro", zero_division=0))

    # Ascending grid order breaks ties with the lowest entailment, then contradiction threshold.
    best = max(product(SENTENCE_GRID, repeat=2), key=lambda pair: macro_f1(*pair))
    return {
        "thresholds": dict(zip(THRESHOLD_KEYS["sentence"], best)),
        "validation_macro_f1": macro_f1(*best),
        "grid_per_threshold": list(SENTENCE_GRID),
        "candidate_0.10_0.25_macro_f1": macro_f1(*SENTENCE_CANDIDATE),
        "support_first_0.50_0.50_macro_f1": macro_f1(0.5, 0.5),
    }


def tune_response(truth, rows):
    import numpy as np

    truth = np.array(truth)
    scores = np.array([response_scores(row) for row in rows])
    thresholds = [tune_threshold(truth[:, j], scores[:, j]) for j in range(len(LABELS))]
    predictions = (scores >= thresholds).astype(int)
    return {
        "thresholds": dict(zip(LABELS, thresholds)),
        "validation_macro_f1": float(f1_score(truth, predictions, average="macro", zero_division=0)),
        "search": "per-label observed validation scores; maximize positive-class F1",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--nli-dir", type=Path, default=SENTENCE_DIR)
    parser.add_argument("--response-nli-dir", type=Path, default=RESPONSE_DIR)
    parser.add_argument("--variant", choices=("both", "sentence", "response"), default="both")
    args = parser.parse_args()

    full = load_qa(args.data_dir / "qa_val.jsonl", "val")
    configs = []
    if args.variant in ("both", "sentence"):
        sentence_source = load_qa(args.data_dir / "qa_val_sentences.jsonl", "val", sentence_level=True)
        path = args.nli_dir / "val_predictions.jsonl"
        rows = load_predictions(path, sentence_source, sentence_level=True)
        configs.append((args.nli_dir, "sentence", rows, tune_sentence))
    if args.variant in ("both", "response"):
        rows = load_predictions(args.response_nli_dir / "val_predictions.jsonl", full)
        configs.append((args.response_nli_dir, "response", rows, tune_response))

    for directory, variant, rows, tune in configs:
        if rows.keys() != full.keys() or any(row["true_response_labels"] != full[rid]["labels"] for rid, row in rows.items()):
            raise ValueError(f"{variant} NLI validation IDs/labels differ from full QA validation data")
        config = {**validation_config(variant), **tune([full[rid]["labels"] for rid in full], [rows[rid] for rid in full])}
        path = directory / "validation_thresholds.json"
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"{variant}: {config['thresholds']}; validation macro-F1={config['validation_macro_f1']:.6f}")
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
