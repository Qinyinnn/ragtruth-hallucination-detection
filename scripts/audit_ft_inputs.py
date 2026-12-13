"""Validate fine-tuning inputs/labels and audit the 512-token overflow strategy.

Run from the repository root:
    python scripts/audit_ft_inputs.py                  # train + val (default)
    python scripts/audit_ft_inputs.py --splits train val test   # only after model selection is final

Checks (any failure raises):
  * response/evidence sentence offsets match the original text;
  * span-derived sentence labels OR-reconstruct the original response labels;
  * every encoded input is <= MAX_LEN tokens and ends with the intact hypothesis;
  * encoding is deterministic (two passes give the same fingerprint).
Reports how many inputs exceed MAX_LEN once the question is added, and how much
evidence the deterministic dropping strategy removes. Reads data/processed only.
"""
import argparse
import json
import statistics as st
from collections import Counter
from pathlib import Path

from ft_common import (DATA_DIR, MAX_LEN, MODEL_ID, MODEL_REVISION, encode_split,
                       encoding_fingerprint, load_tokenizer, read_jsonl, sentences_path)


def dist(values):
    if not values:
        return {"count": 0}
    return {"count": len(values), "mean": round(st.mean(values), 2), "median": st.median(values),
            "max": max(values), "min": min(values)}


def audit_split(split, tok, data_dir, max_len, n_examples):
    records, enc = encode_split(split, tok, data_dir, max_len)
    _, enc2 = encode_split(split, tok, data_dir, max_len)
    fp1, fp2 = encoding_fingerprint(enc), encoding_fingerprint(enc2)
    if fp1 != fp2:
        raise RuntimeError(f"{split}: encoding is not deterministic")

    by_id = {str(r["id"]): r for r in records}
    # Hypothesis must survive intact at the end: [CLS] premise [SEP] hypothesis [SEP]
    for e in enc:
        hyp = by_id[e.response_id]["response_sentences"][e.sentence_idx]["text"]
        hyp_ids = tok(hyp, add_special_tokens=False)["input_ids"]
        if e.n_tokens > max_len or e.input_ids[-1 - len(hyp_ids):-1] != hyp_ids:
            raise RuntimeError(f"{split}: bad encoding for {e.response_id}/{e.sentence_idx}")

    # Reference: pair length WITHOUT the question prefix (matches sentence_audit.json)
    no_q_over = 0
    for r in records:
        ctx = [r["context"]] * len(r["response_sentences"])
        hyps = [s["text"] for s in r["response_sentences"]]
        no_q_over += sum(len(x) > max_len for x in tok(ctx, hyps, truncation=False)["input_ids"])

    over = [e for e in enc if e.overflow]
    label_counts = Counter(tuple(e.labels) for e in enc)
    n = len(enc)
    report = {
        "responses": len(records),
        "sentences": n,
        "sentence_label_counts": {str(list(k)): v for k, v in sorted(label_counts.items())},
        "or_reconstruction_mismatches": 0,  # validate_record raises otherwise
        "input_tokens_with_question": dist([e.full_tokens for e in enc]),
        "over_limit_without_question": no_q_over,
        "over_limit_with_question": len(over),
        "pct_over_limit_with_question": round(100 * len(over) / n, 3),
        "responses_with_any_overflow": len({e.response_id for e in over}),
        "overflow_positive_sentences": {lab: sum(e.labels[k] for e in over) for k, lab in enumerate(("evident_conflict", "baseless_info"))},
        "overflow_excess_tokens": dist([e.full_tokens - max_len for e in over]),
        "dropped_evidence_sentences_per_input": dist([len(e.dropped_evidence) for e in over]),
        "dropped_evidence_tokens_per_input": dist([e.dropped_tokens for e in over]),
        "pct_evidence_sentences_kept_in_overflow_inputs": round(100 * (1 - sum(len(e.dropped_evidence) for e in over) / max(1, sum(len(by_id[e.response_id]["evidence_sentences"]) for e in over))), 2),
        "inputs_dropping_any_hypothesis_overlapping_sentence": sum(e.dropped_relevant > 0 for e in over),
        "final_input_tokens": dist([e.n_tokens for e in enc]),
        "encoding_fingerprint_sha256": fp1,
        "examples": [],
    }
    for e in over[:n_examples]:
        r = by_id[e.response_id]
        report["examples"].append({
            "response_id": e.response_id, "sentence_idx": e.sentence_idx,
            "hypothesis": r["response_sentences"][e.sentence_idx]["text"][:200],
            "tokens_before": e.full_tokens, "tokens_after": e.n_tokens,
            "dropped": [r["evidence_sentences"][d]["text"][:120] for d in e.dropped_evidence],
        })
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    tok = load_tokenizer()
    out = {"model_id": MODEL_ID, "revision": MODEL_REVISION, "max_len": args.max_len,
           "premise_format": "Question: {query}\\n\\nPassages: {context}",
           "overflow_strategy": "drop whole evidence sentences, least relevant first: key=(content words shared with "
                                "hypothesis, shared with question, longer first, later first); kept sentences stay in "
                                "original order; non-adjacent gaps joined with ' ... '; hypothesis never truncated",
           "splits": {}}
    for split in args.splits:
        if not sentences_path(split, args.data_dir).exists():
            raise FileNotFoundError(sentences_path(split, args.data_dir))
        rep = audit_split(split, tok, args.data_dir, args.max_len, args.examples)
        out["splits"][split] = rep
        print(f"[{split}] responses={rep['responses']} sentences={rep['sentences']} "
              f"over {args.max_len}: without question={rep['over_limit_without_question']} "
              f"with question={rep['over_limit_with_question']} ({rep['pct_over_limit_with_question']}%) "
              f"| dropped/input median={rep['dropped_evidence_sentences_per_input'].get('median')} "
              f"| inputs dropping a hypothesis-overlapping sentence={rep['inputs_dropping_any_hypothesis_overlapping_sentence']} "
              f"| fingerprint={rep['encoding_fingerprint_sha256'][:12]}", flush=True)

    output = args.output or Path("results/finetune_qa_nli") / f"input_audit_{'_'.join(args.splits)}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
