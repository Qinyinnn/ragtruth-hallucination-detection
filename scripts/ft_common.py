"""Shared code for QA-only, sentence-level fine-tuning of NLI-DeBERTa.

Used by:
    scripts/audit_ft_inputs.py   input/label validation and overflow audit
    scripts/train_ft_nli.py      fine-tuning (weighted BCE, two sigmoid outputs)
    scripts/eval_ft_nli.py       sentence scores -> response scores -> metrics

Design (see docs/finetune_qa_nli.md):
  * One example = one response sentence.
    premise    = "Question: {query}\n\nPassages: {context}"
    hypothesis = the response sentence
  * Sentence labels = [evident_conflict, baseless_info], positive if ANY original
    span of that type overlaps the sentence (same definition as
    scripts/audit_sentence_labels.py). Response labels are never copied to sentences.
  * Inputs longer than MAX_LEN drop whole evidence sentences, least relevant first
    (deterministic lexical-overlap ranking), never by cutting the end of the context.
  * Response score per label = max over its sentences (soft OR).

This module only READS data/processed/*.jsonl; it never writes there.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LABELS = ("evident_conflict", "baseless_info")
MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
MAX_LEN = 512
DATA_DIR = Path("data/processed")
GAP_MARKER = " ... "  # joins non-adjacent evidence sentences after overflow dropping

# --------------------------------------------------------------------------
# Data loading and labels
# --------------------------------------------------------------------------


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sentences_path(split, data_dir=DATA_DIR):
    return Path(data_dir) / f"qa_{split}_sentences.jsonl"


def sentence_labels(sentence):
    """[conflict, baseless]: 1 if any overlapping original span has that label."""
    labels = [0, 0]
    for span in sentence["span_overlaps"]:
        name = span["consistent_processed_label"]
        if name not in LABELS:
            raise ValueError(f"Unknown span label {name!r}")
        labels[LABELS.index(name)] = 1
    return labels


def validate_record(record):
    """Raise if a sentence-level record is inconsistent with its response labels."""
    rid = record["id"]
    sents = record["response_sentences"]
    if not sents:
        raise ValueError(f"{rid}: no response sentences")
    if [s["idx"] for s in sents] != list(range(len(sents))):
        raise ValueError(f"{rid}: response sentence indices are not 0..n-1")
    if [e["idx"] for e in record["evidence_sentences"]] != list(range(len(record["evidence_sentences"]))):
        raise ValueError(f"{rid}: evidence sentence indices are not 0..n-1")
    for s in sents:
        if record["output"][s["start"]:s["end"]] != s["text"]:
            raise ValueError(f"{rid}: response sentence offsets do not match text")
    for e in record["evidence_sentences"]:
        if record["context"][e["start"]:e["end"]] != e["text"]:
            raise ValueError(f"{rid}: evidence sentence offsets do not match text")
    labels = [sentence_labels(s) for s in sents]
    reconstructed = [max(lab[k] for lab in labels) for k in range(2)]
    if reconstructed != list(record["labels"]):
        raise ValueError(f"{rid}: OR of sentence labels {reconstructed} != response labels {record['labels']}")
    return labels


# --------------------------------------------------------------------------
# Input construction with deterministic overflow handling
# --------------------------------------------------------------------------

_STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have he her his
    how i if in into is it its may might more most no not of on or our she should so such than
    that the their them then there these they this those to was we were what when where which
    who whom why will with would you your also about after all any because before both each
    other over same some through under until up very""".split()
)
_WORD = re.compile(r"[a-z0-9]+")


def content_words(text):
    return {w for w in _WORD.findall(text.lower()) if (w not in _STOPWORDS and len(w) > 1) or w.isdigit()}


def build_premise(query, context_body):
    return f"Question: {query}\n\nPassages: {context_body}"


def join_evidence(context, evidence, keep_idx):
    """Rebuild the passages from kept evidence sentences, in original order.

    Adjacent kept sentences keep the original text between them; gaps left by
    dropped sentences are replaced by GAP_MARKER so the model sees a discontinuity.
    """
    keep = sorted(keep_idx)
    parts = []
    for j, i in enumerate(keep):
        if j:
            prev = keep[j - 1]
            parts.append(context[evidence[prev]["end"]:evidence[i]["start"]] if i == prev + 1 else GAP_MARKER)
        parts.append(evidence[i]["text"])
    return "".join(parts)


@dataclass
class EncodedSentence:
    response_id: str
    sentence_idx: int
    input_ids: list
    labels: list
    n_tokens: int
    overflow: bool = False
    full_tokens: int = 0  # length before dropping (equals n_tokens if no overflow)
    dropped_evidence: list = field(default_factory=list)  # evidence idx dropped
    dropped_relevant: int = 0  # dropped sentences sharing >=1 content word with the hypothesis
    dropped_tokens: int = 0


def pair_length(tokenizer, premise, hypothesis):
    return len(tokenizer(premise, hypothesis, truncation=False)["input_ids"])


def drop_order(evidence, hypothesis, query):
    """Evidence indices in the order they are dropped (least relevant first).

    Key (ascending = dropped earlier):
      1. number of content words shared with the hypothesis
      2. number of content words shared with the question
      3. longer sentences first (frees the most tokens per dropped sentence)
      4. later sentences first
    """
    hyp, q = content_words(hypothesis), content_words(query)
    keyed = []
    for e in evidence:
        words = content_words(e["text"])
        keyed.append(((len(words & hyp), len(words & q), -e["n_tokens"], -e["idx"]), e["idx"], len(words & hyp)))
    keyed.sort()
    return [(idx, hyp_overlap) for _, idx, hyp_overlap in keyed]


def encode_record(record, tokenizer, max_len=MAX_LEN, labels=None):
    """Encode every response sentence of one record. Deterministic."""
    if labels is None:
        labels = validate_record(record)
    rid = str(record["id"])
    query, context, evidence = record["query"], record["context"], record["evidence_sentences"]
    full_premise = build_premise(query, context)
    hyps = [s["text"] for s in record["response_sentences"]]
    enc = tokenizer([full_premise] * len(hyps), hyps, truncation=False)["input_ids"]

    out = []
    for i, (ids, hyp) in enumerate(zip(enc, hyps)):
        item = EncodedSentence(rid, i, ids, labels[i], len(ids), full_tokens=len(ids))
        if len(ids) > max_len:
            item.overflow = True
            keep = {e["idx"] for e in evidence}
            for idx, hyp_overlap in drop_order(evidence, hyp, query):
                keep.discard(idx)
                item.dropped_evidence.append(idx)
                item.dropped_relevant += int(hyp_overlap > 0)
                premise = build_premise(query, join_evidence(context, evidence, keep))
                ids = tokenizer(premise, hyp, truncation=False)["input_ids"]
                if len(ids) <= max_len:
                    break
            if len(ids) > max_len:
                raise ValueError(f"{rid}/{i}: cannot fit within {max_len} tokens even after dropping evidence")
            item.input_ids, item.n_tokens = ids, len(ids)
            item.dropped_tokens = sum(evidence[d]["n_tokens"] for d in item.dropped_evidence)
        out.append(item)
    return out


def encode_split(split, tokenizer, data_dir=DATA_DIR, max_len=MAX_LEN):
    """Return (records, encoded sentences) for a split; validates every record."""
    records = read_jsonl(sentences_path(split, data_dir))
    ids = [str(r["id"]) for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{split}: duplicate response ids")
    encoded = []
    for r in records:
        encoded.extend(encode_record(r, tokenizer, max_len))
    return records, encoded


def encoding_fingerprint(encoded):
    h = hashlib.sha256()
    for e in encoded:
        h.update(f"{e.response_id}|{e.sentence_idx}|{e.labels}|".encode())
        h.update(np.asarray(e.input_ids, dtype=np.int32).tobytes())
    return h.hexdigest()


def load_tokenizer(model_id=MODEL_ID, revision=MODEL_REVISION):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.model_max_length = 10**6  # we enforce MAX_LEN ourselves; silence length warnings
    return tok


# --------------------------------------------------------------------------
# Torch dataset / collator
# --------------------------------------------------------------------------


class SentenceDataset:
    """Minimal map-style dataset; only model inputs and labels are exposed."""

    def __init__(self, encoded):
        self.items = encoded

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e = self.items[i]
        return {"input_ids": e.input_ids, "labels": e.labels}


class PadCollator:
    def __init__(self, pad_token_id):
        self.pad = pad_token_id

    def __call__(self, batch):
        import torch

        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
            mask[i, :n] = 1
        labels = torch.tensor([b["labels"] for b in batch], dtype=torch.float)
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


# --------------------------------------------------------------------------
# Model: two independent sigmoid outputs, configurable head initialisation
# --------------------------------------------------------------------------


def build_model(model_id=MODEL_ID, revision=MODEL_REVISION, head_init="nli", seed=42):
    """Load the encoder and install a 2-unit head for [conflict, baseless].

    head_init="nli": warm start from the 3-way NLI head (requires an NLI checkpoint)
        w_conflict = w_contradiction - w_entailment
        w_baseless = w_neutral       - w_entailment
      so the initial logits are log P(contra)/P(entail) and log P(neutral)/P(entail).
      This is only an initialisation: NLI "neutral" is NOT the same as RAGTruth
      "baseless info" (see docs/finetune_qa_nli.md); fine-tuning re-learns both.
    head_init="random": N(0, initializer_range) weights, zero bias (standard HF init).
    """
    import torch
    from transformers import AutoModelForSequenceClassification

    if head_init not in ("nli", "random"):
        raise ValueError(f"head_init must be 'nli' or 'random', got {head_init!r}")
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision)
    old = model.classifier
    hidden = old.in_features
    new = torch.nn.Linear(hidden, len(LABELS))

    if head_init == "nli":
        label2id = {k.lower(): v for k, v in model.config.label2id.items()}
        needed = ("entailment", "neutral", "contradiction")
        if old.out_features != 3 or not all(k in label2id for k in needed):
            raise ValueError(
                f"head_init='nli' needs a 3-way NLI head with labels {needed}; "
                f"{model_id} has {model.config.id2label}. Use --head-init random."
            )
        e, n, c = (label2id[k] for k in needed)
        with torch.no_grad():
            W, b = old.weight, old.bias
            new.weight.copy_(torch.stack([W[c] - W[e], W[n] - W[e]]))
            new.bias.copy_(torch.stack([b[c] - b[e], b[n] - b[e]]))
    else:
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            new.weight.normal_(0.0, model.config.initializer_range, generator=gen)
            new.bias.zero_()

    model.classifier = new
    model.num_labels = len(LABELS)
    model.config.num_labels = len(LABELS)
    model.config.id2label = dict(enumerate(LABELS))
    model.config.label2id = {k: i for i, k in enumerate(LABELS)}
    model.config.problem_type = "multi_label_classification"
    model.config.ft_head_init = head_init
    model.config.ft_base_model = f"{model_id}@{revision}"
    return model


# --------------------------------------------------------------------------
# Aggregation and metrics
# --------------------------------------------------------------------------


def aggregate_max(encoded, sentence_probs):
    """Sentence probabilities -> {response_id: [max p_conflict, max p_baseless]}."""
    scores = {}
    for e, p in zip(encoded, sentence_probs):
        cur = scores.setdefault(e.response_id, [0.0, 0.0])
        cur[0], cur[1] = max(cur[0], float(p[0])), max(cur[1], float(p[1]))
    return scores


def prf(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn,
            "support": int((y == 1).sum()), "predicted_positives": int((pred == 1).sum())}


def ranking_metrics(y, s):
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y)
    if y.min() == y.max():
        return {"auroc": float("nan"), "average_precision": float("nan")}
    return {"auroc": float(roc_auc_score(y, s)), "average_precision": float(average_precision_score(y, s))}


def best_f1_threshold(y, s):
    """Threshold maximising F1 for rule `score >= t`; ties -> the higher threshold."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    best_t, best_f = 1.0, -1.0
    for t in np.unique(s)[::-1]:  # descending, so the first maximum is the highest threshold
        f = prf(y, (s >= t).astype(int))["f1"]
        if f > best_f + 1e-12:
            best_t, best_f = float(t), f
    return best_t, best_f


def response_arrays(records, scores):
    """Aligned (ids, y[n,2], s[n,2]) for the records that have scores, in file order."""
    kept = [r for r in records if str(r["id"]) in scores]
    ids = [str(r["id"]) for r in kept]
    y = np.array([r["labels"] for r in kept], dtype=int)
    s = np.array([scores[i] for i in ids], dtype=float)
    return ids, y, s
