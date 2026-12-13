"""Pick real test-set error cases for the response-level length-only LR baseline.

Run from the repository root:
    python scripts/lr_error_examples.py

Uses the same model and threshold rule as sentence_length_logistic_baseline.py
(log(1 + response_tokens), class_weight="balanced", threshold tuned for F1 on
validation). For each label it prints:
  * false positives on LONG responses  (long but no hallucination)
  * false negatives on SHORT responses (short but hallucinated)
Output is also saved to results/sentence_length_logistic/lr_error_examples.txt
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

LABELS = ("evident_conflict", "baseless_info")
SPAN_TYPES = {"evident_conflict": ("Evident Conflict", "Subtle Conflict"),
              "baseless_info": ("Evident Baseless Info", "Subtle Baseless Info")}
N_EXAMPLES = 3
DATA = Path("data/processed")
OUT = Path("results/sentence_length_logistic/lr_error_examples.txt")


def load(split):
    with (DATA / f"qa_{split}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def feat(rows):
    return np.log1p(np.array([r["response_tokens"] for r in rows], dtype=float))[:, None]


def tune(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def clip(text, n=400):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + " ..."


def main():
    train, val, test = load("train"), load("val"), load("test")
    lines = []
    for j, lab in enumerate(LABELS):
        y_tr = np.array([r["labels"][j] for r in train])
        y_va = np.array([r["labels"][j] for r in val])
        y_te = np.array([r["labels"][j] for r in test])
        m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(feat(train), y_tr)
        thr = tune(y_va, m.predict_proba(feat(val))[:, 1])
        s_te = m.predict_proba(feat(test))[:, 1]
        pred = (s_te >= thr).astype(int)
        lengths = np.array([r["response_tokens"] for r in test])
        min_len_flagged = int(lengths[pred == 1].min()) if pred.any() else None

        lines.append("=" * 80)
        lines.append(f"LABEL: {lab}   threshold={thr:.3f}   "
                     f"(= flags every test response with >= {min_len_flagged} tokens)")
        lines.append(f"test: TP={int(((pred==1)&(y_te==1)).sum())} FP={int(((pred==1)&(y_te==0)).sum())} "
                     f"FN={int(((pred==0)&(y_te==1)).sum())} TN={int(((pred==0)&(y_te==0)).sum())}")

        fp = [i for i in np.argsort(-lengths) if pred[i] == 1 and y_te[i] == 0][:N_EXAMPLES]
        fn = [i for i in np.argsort(lengths) if pred[i] == 0 and y_te[i] == 1][:N_EXAMPLES]
        for kind, idxs in (("FALSE POSITIVE (long, no hallucination)", fp),
                           ("FALSE NEGATIVE (short, hallucinated)", fn)):
            lines.append("-" * 80)
            lines.append(kind)
            for i in idxs:
                r = test[i]
                spans = [sp for sp in r.get("original_spans", [])
                         if sp.get("label_type") in SPAN_TYPES[lab]]
                lines.append(f"\n  id={r['id']}  tokens={r['response_tokens']}  score={s_te[i]:.3f}  "
                             f"true labels [conflict, baseless]={r['labels']}")
                lines.append(f"  QUESTION: {clip(r['query'], 200)}")
                lines.append(f"  RESPONSE: {clip(r['output'])}")
                for sp in spans:
                    lines.append(f"  HALLUCINATED SPAN ({sp.get('label_type')}): {clip(sp.get('text'), 200)}")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
