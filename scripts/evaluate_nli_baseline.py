"""Score every evidence-sentence/claim-sentence pair with frozen NLI."""
import argparse
from pathlib import Path

from nli_data import (
    DATA_DIR, MAX_LENGTH, SENTENCE_DIR, SPLIT_SIZES, load_model, load_predictions,
    load_qa, prediction_writer, sentence_labels,
)


def run_inference(example, tokenizer, model, device, batch_size):
    import torch

    evidence = example["evidence_sentences"]
    claims = example["response_sentences"]
    # Claim-major, with the evidence sentence as premise and the claim as hypothesis.
    pairs = [(ev["text"], claim["text"]) for claim in claims for ev in evidence]
    all_probs = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        inputs = tokenizer(
            [p[0] for p in batch], [p[1] for p in batch],
            padding=True, truncation=False, return_tensors="pt",
        ).to(device)
        if inputs["input_ids"].shape[1] > MAX_LENGTH:
            raise ValueError(f"Unexpected overlength pair in response {example['id']}")
        with torch.inference_mode():
            probs = torch.softmax(model(**inputs).logits, dim=-1)
        all_probs.extend(probs.cpu().tolist())

    n_evidence = len(evidence)
    return {
        "response_id": example["id"],
        "true_response_labels": example["labels"],
        "n_evidence_sentences": n_evidence,
        "n_response_sentences": len(claims),
        "claims": [
            {
                "sentence_idx": claim["idx"],
                "true_sentence_labels": sentence_labels(claim),
                "pair_probabilities": all_probs[i * n_evidence:(i + 1) * n_evidence],
            }
            for i, claim in enumerate(claims)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLIT_SIZES, default="val")
    parser.add_argument("--data", type=Path, help="Override the split's preprocessed sentence JSONL path")
    parser.add_argument("--output-dir", type=Path, default=SENTENCE_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    data_path = args.data or DATA_DIR / f"qa_{args.split}_sentences.jsonl"
    source = load_qa(data_path, args.split, sentence_level=True)
    path = args.output_dir / f"{args.split}_predictions.jsonl"
    with prediction_writer(path) as append:
        completed = load_predictions(path, source, sentence_level=True, allow_missing=True)
        pending = source.keys() - completed.keys()
        print(f"{args.split}: {len(completed)}/{len(source)} responses already saved", flush=True)
        if not pending:
            return

        tokenizer, model, device = load_model(args.device)
        new_pairs = 0
        processed = len(completed)
        for rid, example in source.items():
            if rid not in pending:
                continue
            result = run_inference(example, tokenizer, model, device, args.batch_size)
            append(result)
            new_pairs += result["n_evidence_sentences"] * result["n_response_sentences"]
            processed += 1
            if processed % 25 == 0:
                print(f"Saved {processed}/{len(source)} responses", flush=True)

    print(f"Saved {processed} responses in {path} ({new_pairs:,} newly scored pairs)")


if __name__ == "__main__":
    main()
