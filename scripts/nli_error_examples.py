"""Write a small, observation-based review of tuned NLI test predictions."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from aggregate_nli_baseline import CONTRADICTION, ENTAILMENT
from lr_error_examples import N_EXAMPLES, SPAN_TYPES, clip
from nli_data import LABELS, LENGTH_CUTS, MAX_LENGTH, check_ids, labels_ok, load_unique


def load_lr_flags(path, full):
    rows = load_unique(path, "response_id")
    check_ids(rows, full, str(path))
    for rid, row in rows.items():
        if not labels_ok(row["predicted_labels"]):
            raise ValueError(f"{path}: invalid LR predictions for {rid}")
        if "true_response_labels" in row and row["true_response_labels"] != full[rid]["labels"]:
            raise ValueError(f"{path}: LR ground truth differs for {rid}")
    return {rid: row["predicted_labels"] for rid, row in rows.items()}


def shared_content_words(claim, evidence):
    words = set(re.findall(r"\b\w+\b", claim.lower()))
    return len(words.intersection(re.findall(r"\b\w+\b", evidence.lower())) - ENGLISH_STOP_WORDS)


def write_error_examples(
    args, full, source, sentence_raw, response_raw, maxima, claim_flags,
    sentence_scores, response_scores, sentence_flags, response_flags, lr_default,
):
    lr_path = args.lr_predictions or lr_default
    lr = load_lr_flags(lr_path, full) if args.lr_predictions or lr_path.is_file() else None
    ids = list(full)
    truncated = {rid: full[rid]["paired_tokens"]["nli_deberta"] > MAX_LENGTH for rid in ids}
    sentence = dict(zip(ids, sentence_flags))
    response = dict(zip(ids, response_flags))
    sent_scores = dict(zip(ids, sentence_scores.tolist()))
    resp_scores = dict(zip(ids, response_scores.tolist()))

    def trigger_count(rid, label_index):
        return sum(flags[label_index] for flags in claim_flags[rid])

    def selected_claim(rid, j):
        flagged = [k for k, flags in enumerate(claim_flags[rid]) if flags[j]]
        # Show the strongest flagged claim, or the strongest candidate for a missed label.
        return max(flagged or range(len(maxima[rid])), key=lambda k: (
            maxima[rid][k][1] if j == 0 else 1 - maxima[rid][k][0]
        ))

    def top_evidence(rid, claim_index, nli_index):
        pairs = sentence_raw[rid]["claims"][claim_index]["pair_probabilities"]
        evidence_index = max(range(len(pairs)), key=lambda i: pairs[i][nli_index])
        return source[rid]["evidence_sentences"][evidence_index]

    def contradiction_overlap(rid):
        index = selected_claim(rid, 0)
        return shared_content_words(
            source[rid]["response_sentences"][index]["text"], top_evidence(rid, index, CONTRADICTION)["text"]
        )

    def case(rid, j):
        row, segmented = full[rid], source[rid]
        claim_index = selected_claim(rid, j)
        claim = segmented["response_sentences"][claim_index]
        max_e, max_c = maxima[rid][claim_index]
        label = LABELS[j]
        lines = [
            f"  id={rid}  tokens={row['response_tokens']}  true labels [conflict, baseless]={row['labels']}",
            f"  Sentence NLI flags={sentence[rid]}  ranking scores={[round(s, 4) for s in sent_scores[rid]]}",
            f"  Response NLI flags={response[rid]}  ranking scores={[round(s, 4) for s in resp_scores[rid]]}"
            f"  argmax={response_raw[rid]['nli_decision']}",
            f"  Full pair tokens={row['paired_tokens']['nli_deberta']}  truncated={truncated[rid]}",
            f"  QUESTION: {clip(row['query'], 200)}",
            f"  RESPONSE: {clip(row['output'])}",
            f"  SOURCE: {clip(row['context'], 300)}",
            f"  Sentence OR fired for {label} on {trigger_count(rid, j)}/{len(maxima[rid])} claims.",
            f"  CLAIM {claim['idx']}: {clip(claim['text'], 260)}"
            f"  true={sentence_raw[rid]['claims'][claim_index]['true_sentence_labels']}"
            f"  flags={claim_flags[rid][claim_index]}  E_s={max_e:.4f}  C_s={max_c:.4f}",
        ]
        for name, k in (("ENTAILMENT", ENTAILMENT), ("CONTRADICTION", CONTRADICTION)):
            evidence = top_evidence(rid, claim_index, k)
            lines.append(f"  TOP {name} EVIDENCE {evidence['idx']}: {clip(evidence['text'], 260)}")
            if k == CONTRADICTION:
                lines.append(f"  Shared words in claim and top contradiction evidence (excluding stop words): "
                             f"{shared_content_words(claim['text'], evidence['text'])}")
        for span in row["original_spans"]:
            if span.get("label_type") in SPAN_TYPES[label]:
                lines.append(f"  HALLUCINATED SPAN ({span['label_type']}): {clip(span.get('text'), 200)}")
        if truncated[rid]:
            lines.append(f"  ORIGINAL SOURCE TAIL: {clip(row['context'][-300:], 300)}")
        if lr is not None:
            lines.append(f"  Saved length-only LR flags={lr[rid]}")
        return lines

    def append_cases(lines, title, examples, j):
        lines.extend(["-" * 80, f"{title} (showing {min(len(examples), N_EXAMPLES)} of {len(examples)})"])
        for rid in examples[:N_EXAMPLES]:
            lines.append("")
            lines.extend(case(rid, j))

    for name, directory, predictions, scores in (
        ("Sentence NLI", args.nli_dir, sentence, sent_scores),
        ("Response NLI", args.response_nli_dir, response, resp_scores),
    ):
        is_sentence = name == "Sentence NLI"
        lines = [
            f"{name} test review | validation-tuned rule | {len(ids)} responses",
            "For sentence conflict false positives, prioritize single OR triggers and low word overlap with the highest-contradiction evidence. Review topical relevance manually.",
            "Truncation records the input length condition. A truncated error does not establish that clipping caused the error.",
            "Both models' outputs are shown in each example. E_s, C_s and the cited evidence pairs come from sentence NLI.",
            f"Length-only LR flags from {lr_path}." if lr is not None else "Short-case comparison requires saved test LR predictions.",
        ]
        for j, label in enumerate(LABELS):
            lines += ["", "=" * 80, f"LABEL: {label}"]
            fps = [rid for rid in ids if predictions[rid][j] == 1 and full[rid]["labels"][j] == 0]
            fns = [rid for rid in ids if predictions[rid][j] == 0 and full[rid]["labels"][j] == 1]
            if is_sentence:
                lines.append(f"Sentence OR false positives with one flagged claim: "
                             f"{sum(trigger_count(rid, j) == 1 for rid in fps)}/{len(fps)}.")
                fps.sort(key=lambda rid: (
                    trigger_count(rid, j), contradiction_overlap(rid) if j == 0 else 0,
                    -scores[rid][j], rid,
                ))
                fns.sort(key=lambda rid: (-scores[rid][j], rid))
            else:
                lines.append(f"Truncated inputs among errors: FP={sum(truncated[rid] for rid in fps)}, "
                             f"FN={sum(truncated[rid] for rid in fns)}.")
                fps.sort(key=lambda rid: (not truncated[rid], -scores[rid][j], rid))
                fns.sort(key=lambda rid: (not truncated[rid], -scores[rid][j], rid))
            append_cases(lines, "FALSE POSITIVES", fps, j)
            append_cases(lines, "FALSE NEGATIVES", fns, j)
            if is_sentence:
                disagreements = [rid for rid in ids if sentence[rid][j] != response[rid][j]]
                disagreements.sort(key=lambda rid: (not truncated[rid], full[rid]["response_tokens"], rid))
                append_cases(lines, "SENTENCE/RESPONSE DISAGREEMENTS", disagreements, j)
            if lr is not None:
                short = [
                    rid for rid in ids if full[rid]["response_tokens"] <= LENGTH_CUTS[0]
                    and full[rid]["labels"][j] == predictions[rid][j] == 1 and lr[rid][j] == 0
                ]
                short.sort(key=lambda rid: (full[rid]["response_tokens"], rid))
                append_cases(lines, "SHORT ANNOTATED POSITIVES DETECTED BY NLI AND MISSED BY LR", short, j)
        path = directory / "test_error_examples.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved {path}")
