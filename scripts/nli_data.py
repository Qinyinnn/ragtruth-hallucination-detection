"""Shared QA schemas and resumable output for the frozen NLI baselines."""
import json
import math
from contextlib import contextmanager
from pathlib import Path

MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
MAX_LENGTH = 512
LENGTH_CUTS = (108, 171)
NLI_LABELS = ("entailment", "neutral", "contradiction")
NLI_TO_FLAGS = {"entailment": [0, 0], "neutral": [0, 1], "contradiction": [1, 0]}
LABELS = ("evident_conflict", "baseless_info")
SPLIT_SIZES = {"val": 774, "test": 900}
SENTENCE_PAIRS = {"val": 78_125, "test": 83_236}
DATA_DIR = Path("data/processed")
SENTENCE_DIR = Path("results/nli_baseline")
RESPONSE_DIR = Path("results/response_nli")


def load_unique(path, key):
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {path}, line {lineno}") from exc
            rid = str(row[key])
            if rid in rows:
                raise ValueError(f"Duplicate ID {rid} in {path}")
            rows[rid] = row
    return rows


def labels_ok(value):
    return isinstance(value, list) and len(value) == 2 and all(type(v) is int and v in (0, 1) for v in value)


def sentence_labels(sentence):
    return [
        int(any(span["consistent_processed_label"] == label for span in sentence["span_overlaps"]))
        for label in LABELS
    ]


def or_labels(rows):
    return [int(any(row[j] for row in rows)) for j in range(len(LABELS))]


def load_qa(path, split, *, sentence_level=False):
    rows = load_unique(path, "id")
    if len(rows) != SPLIT_SIZES[split]:
        raise ValueError(f"{path}: expected {SPLIT_SIZES[split]} {split} responses, got {len(rows)}")
    original_split = "train" if split == "val" else "test"
    n_pairs = 0
    for rid, row in rows.items():
        if row["task_type"] != "QA" or row["original_split"] != original_split or not labels_ok(row["labels"]):
            raise ValueError(f"{path}: invalid QA split or labels for {rid}")
        if sentence_level:
            evidence, claims = row["evidence_sentences"], row["response_sentences"]
            if (row["split"] != split or not evidence or not claims
                    or row["label_names"] != list(LABELS)
                    or row["response_labels"] != dict(zip(LABELS, row["labels"]))):
                raise ValueError(f"{path}: invalid sentence source for {rid}")
            n_pairs += len(evidence) * len(claims)
        elif type(row["response_tokens"]) is not int or type(row["paired_tokens"]["nli_deberta"]) is not int:
            raise ValueError(f"{path}: invalid token counts for {rid}")
    if sentence_level and n_pairs != SENTENCE_PAIRS[split]:
        raise ValueError(f"{path}: expected {SENTENCE_PAIRS[split]} pairs, got {n_pairs}")
    return rows


def check_ids(rows, source, description, *, allow_missing=False):
    extra = rows.keys() - source.keys()
    missing = source.keys() - rows.keys()
    if extra or (missing and not allow_missing):
        raise ValueError(
            f"{description}: {len(extra)} unexpected IDs (e.g. {sorted(extra)[:3]}), "
            f"{len(missing)} missing IDs (e.g. {sorted(missing)[:3]})"
        )


def check_probabilities(values, location):
    if (len(values) != len(NLI_LABELS)
            or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in values)
            or not math.isclose(sum(values), 1.0, abs_tol=1e-5)):
        raise ValueError(f"Invalid NLI probability triplet for {location}")


def load_predictions(path, source, *, sentence_level=False, allow_missing=False):
    rows = load_unique(path, "response_id")
    check_ids(rows, source, str(path), allow_missing=allow_missing)
    for rid, row in rows.items():
        example = source[rid]
        if not labels_ok(row["true_response_labels"]) or row["true_response_labels"] != example["labels"]:
            raise ValueError(f"Response label mismatch for {rid}")
        if sentence_level:
            claims = example["response_sentences"]
            n_evidence = len(example["evidence_sentences"])
            if (row["n_evidence_sentences"] != n_evidence
                    or row["n_response_sentences"] != len(claims) or len(row["claims"]) != len(claims)):
                raise ValueError(f"Evidence/claim count mismatch for {rid}")
            for claim, expected in zip(row["claims"], claims):
                probabilities = claim["pair_probabilities"]
                if claim["sentence_idx"] != expected["idx"] or len(probabilities) != n_evidence:
                    raise ValueError(f"Evidence/claim alignment mismatch for {rid}")
                if claim["true_sentence_labels"] != sentence_labels(expected):
                    raise ValueError(f"Sentence label mismatch for {rid}:{expected['idx']}")
                for values in probabilities:
                    check_probabilities(values, f"{rid}:{expected['idx']}")
            if or_labels([claim["true_sentence_labels"] for claim in row["claims"]]) != example["labels"]:
                raise ValueError(f"Sentence labels do not OR to response labels for {rid}")
        else:
            probabilities = row["nli_probabilities"]
            if set(probabilities) != set(NLI_LABELS):
                raise ValueError(f"Unexpected NLI probability keys for {rid}")
            check_probabilities(list(probabilities.values()), rid)
            argmax = max(NLI_LABELS, key=probabilities.__getitem__)
            if row["nli_decision"] != argmax or row["predicted_labels"] != NLI_TO_FLAGS[argmax]:
                raise ValueError(f"Argmax prediction mismatch for {rid}")
            # Legacy validation rows have only the preprocessed untruncated length.
            if ("input_tokens" in row or "truncated" in row) and (
                row.get("input_tokens") != example["paired_tokens"]["nli_deberta"]
                or row.get("truncated") is not (row["input_tokens"] > MAX_LENGTH)
            ):
                raise ValueError(f"Truncation metadata mismatch for {rid}")
    return rows


@contextmanager
def prediction_writer(path):
    """Serialize writers and repair only an interrupted final JSONL record."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another inference process is writing {path}") from exc
        handle.seek(0)
        while line := handle.readline():
            if not line.endswith(b"\n"):
                try:
                    json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    handle.truncate(handle.tell() - len(line))
                    print(f"Discarded interrupted final record in {path}", flush=True)
                else:
                    handle.write(b"\n")
        handle.flush()

        def append(row):
            handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            handle.flush()

        yield append


def load_model(device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    expected = dict(enumerate(NLI_LABELS))
    if model.config.id2label != expected:
        raise ValueError(f"Unexpected checkpoint label order: {model.config.id2label}; expected {expected}")
    print(f"Device={device}; checkpoint={MODEL_ID}@{MODEL_REVISION}; NLI order={expected}", flush=True)
    return tokenizer, model.to(device).eval(), device
