# Frozen NLI comparison on QA validation (774 responses)

| Method | Decision rule | Macro-F1 | Conflict P | Conflict R | Conflict F1 | Conflict AUROC | Conflict AP | Baseless P | Baseless R | Baseless F1 | Baseless AUROC | Baseless AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flag-all | Always positive | 0.2570 | 0.0685 | 1.0000 | 0.1282 | 0.5000 | 0.0685 | 0.2390 | 1.0000 | 0.3858 | 0.5000 | 0.2390 |
| Response length LR | Saved LR metrics unavailable | — | — | — | — | — | — | — | — | — | — | — |
| Sentence length LR | Saved LR metrics unavailable | — | — | — | — | — | — | — | — | — | — | — |
| Sentence NLI support-first tuned | entailment 0.1, contradiction 0.25 | 0.3232 | 0.0993 | 0.8302 | 0.1774 | 0.6301 | 0.1032 | 0.3357 | 0.7784 | 0.4691 | 0.6411 | 0.3302 |
| Sentence NLI max score 0.5 | entailment 0.5, contradiction 0.5 | 0.2964 | 0.0832 | 0.9245 | 0.1526 | 0.6301 | 0.1032 | 0.2899 | 0.9135 | 0.4401 | 0.6411 | 0.3302 |
| Sentence NLI support first 0.5 | entailment 0.5, contradiction 0.5 | 0.3028 | 0.0909 | 0.9245 | 0.1655 | 0.6301 | 0.1032 | 0.2899 | 0.9135 | 0.4401 | 0.6411 | 0.3302 |
| Response NLI thresholds | conflict 0.016267, baseless 0.0218803 | 0.2868 | 0.0922 | 0.7170 | 0.1634 | 0.6052 | 0.1328 | 0.2916 | 0.6919 | 0.4103 | 0.5800 | 0.2860 |
| Response NLI argmax | NLI argmax | 0.1135 | 0.0778 | 0.1321 | 0.0979 | 0.6052 | 0.1328 | 0.2540 | 0.0865 | 0.1290 | 0.5800 | 0.2860 |

Tuned rules use thresholds selected on QA validation. Flag-all uses constant ranking scores.
Sentence NLI uses heuristic ranking scores. They are uncalibrated and do not reproduce support-first decisions.
