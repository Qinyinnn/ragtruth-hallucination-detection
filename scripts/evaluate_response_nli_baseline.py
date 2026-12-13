"""Score one (full context, full response) pair per response with frozen NLI."""
import argparse
from pathlib import Path

from nli_data import (
    DATA_DIR, MAX_LENGTH, NLI_LABELS, NLI_TO_FLAGS, RESPONSE_DIR, SPLIT_SIZES,
    load_model, load_predictions, load_qa, prediction_writer,
)


def infer_pending(pending, tokenizer, model, device, batch_size):
    import torch

    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        premises = [str(row["context"]) for row in batch]
        hypotheses = [str(row["output"]) for row in batch]
        original = tokenizer(premises, hypotheses, add_special_tokens=True, truncation=False)
        token_counts = [len(ids) for ids in original["input_ids"]]
        for row, count in zip(batch, token_counts):
            if count != row["paired_tokens"]["nli_deberta"]:
                raise ValueError(f"Pinned tokenizer length disagrees with preprocessing for {row['id']}")
        inputs = tokenizer(
            premises, hypotheses, truncation="longest_first", max_length=MAX_LENGTH,
            padding=True, return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(**inputs).logits.float(), dim=-1).cpu().tolist()
        for row, values, count in zip(batch, probabilities, token_counts):
            scores = dict(zip(NLI_LABELS, values))
            decision = max(NLI_LABELS, key=scores.__getitem__)
            yield {
                "response_id": str(row["id"]),
                "true_response_labels": row["labels"],
                "predicted_labels": NLI_TO_FLAGS[decision],
                "nli_decision": decision,
                "nli_probabilities": scores,
                "input_tokens": count,
                "truncated": count > MAX_LENGTH,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLIT_SIZES, default="val")
    parser.add_argument("--data", type=Path, help="Override the split's preprocessed response JSONL path")
    parser.add_argument("--output-dir", type=Path, default=RESPONSE_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, choices=[MAX_LENGTH], default=MAX_LENGTH)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    source = load_qa(args.data or DATA_DIR / f"qa_{args.split}.jsonl", args.split)
    path = args.output_dir / f"{args.split}_predictions.jsonl"
    with prediction_writer(path) as append:
        completed = load_predictions(path, source, allow_missing=True)
        pending = [row for rid, row in source.items() if rid not in completed]
        print(f"{args.split}: {len(completed)}/{len(source)} responses already saved", flush=True)
        if pending:
            tokenizer, model, device = load_model(args.device)
            for processed, row in enumerate(
                infer_pending(pending, tokenizer, model, device, args.batch_size), len(completed) + 1
            ):
                append(row)
                if processed % 100 == 0:
                    print(f"Saved {processed}/{len(source)} responses", flush=True)

    truncated = sum(row["paired_tokens"]["nli_deberta"] > MAX_LENGTH for row in source.values())
    print(f"Saved {len(source)} responses in {path}; {truncated} inputs truncated to {MAX_LENGTH} tokens")


if __name__ == "__main__":
    main()
