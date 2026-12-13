# Frozen NLI comparison on QA test (900 responses)

| Method | Decision rule | Macro-F1 | Conflict P | Conflict R | Conflict F1 | Conflict AUROC | Conflict AP | Baseless P | Baseless R | Baseless F1 | Baseless AUROC | Baseless AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flag-all | Always positive | 0.1610 | 0.0289 | 1.0000 | 0.0562 | 0.5000 | 0.0289 | 0.1533 | 1.0000 | 0.2659 | 0.5000 | 0.1533 |
| Response length LR | Saved LR metrics unavailable | — | — | — | — | — | — | — | — | — | — | — |
| Sentence length LR | Saved LR metrics unavailable | — | — | — | — | — | — | — | — | — | — | — |
| Sentence NLI support-first tuned | entailment 0.1, contradiction 0.25 | 0.1936 | 0.0316 | 0.5385 | 0.0597 | 0.5242 | 0.0310 | 0.2093 | 0.7536 | 0.3276 | 0.6366 | 0.2428 |
| Sentence NLI max score 0.5 | entailment 0.5, contradiction 0.5 | 0.1804 | 0.0319 | 0.7692 | 0.0613 | 0.5242 | 0.0310 | 0.1806 | 0.8768 | 0.2995 | 0.6366 | 0.2428 |
| Sentence NLI support first 0.5 | entailment 0.5, contradiction 0.5 | 0.1840 | 0.0358 | 0.7692 | 0.0685 | 0.5242 | 0.0310 | 0.1806 | 0.8768 | 0.2995 | 0.6366 | 0.2428 |
| Response NLI thresholds | conflict 0.016267, baseless 0.0218803 | 0.1671 | 0.0238 | 0.3846 | 0.0447 | 0.4667 | 0.0285 | 0.1872 | 0.6377 | 0.2895 | 0.5961 | 0.1907 |
| Response NLI argmax | NLI argmax | 0.0755 | 0.0227 | 0.0769 | 0.0351 | 0.4667 | 0.0285 | 0.1739 | 0.0870 | 0.1159 | 0.5961 | 0.1907 |

Tuned rules use thresholds selected on QA validation. Flag-all uses constant ranking scores.
Sentence NLI uses heuristic ranking scores. They are uncalibrated and do not reproduce support-first decisions.
