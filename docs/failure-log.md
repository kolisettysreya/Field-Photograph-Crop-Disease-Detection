# Failure Log

This file is the human-reviewed log template. The evaluator writes a
machine-readable list of accepted test misclassifications to
`artifacts/evaluation/<architecture>-failure-log.csv` after a checkpoint is
evaluated.

| Run / checkpoint | Sample ID | Scene | True label | Predicted label | Confidence | Abstained? | Root cause / review | Action / owner |
|---|---|---|---|---|---:|---|---|---|
| Pending first trained run | — | — | — | — | — | — | No trained checkpoint or field-labelled sample was supplied | Train both references; review every accepted critical-slice error |

Do not treat synthetic corruption failures as farmer observations. Keep
accepted wrong predictions, correct abstentions, incorrect non-abstentions,
poor-quality images, label disagreements and out-of-scope inputs distinct.
