# Task 19 synthetic SFT data

Version: task19-synthetic-v1. Original hand-authored examples created for this
experiment, not sampled from a document, model run, human grade, or review output.

Training: 24 records. Validation: 6 records. Held-out comparison: 10 records.
Each split contains factual, conditional, missing-information, scope/unsupported
claim, and citation-selection tasks. Locations and quantities describe fictional
settings; no personal data or credentials are included.

The three JSON files are canonical. IDs are split-specific and stable. Each record
contains a question, numbered evidence passages, a reference completion, and
independently authored required/prohibited propositions. Only question, passages,
and reference completion from the training split enter gradient updates. Validation
is loss-only; held-out examples never enter training or validation loss. Required
and forbidden propositions are for independent evaluation, never part of prompts.

The existing twelve Task 18 fixtures, all six pilot fixtures, and the private
human-review guide are excluded. New subjects include museums, purchases, optics,
food, transport, textiles, and public services; they do not rename the original
restart/packet-delivery definitions or claims. The validator compares against all
existing fixtures, rejects reserved evaluation-domain terms, and rejects duplicate,
high lexical similarity, sequence similarity, or shared eight-word spans across
new records. These heuristics supplement manual domain review; they cannot certify
semantic novelty against all possible paraphrases or unknown external benchmarks.

Answers preserve qualifications and avoid unstated assertions. Missing-information
targets use the exact abstention string. Two-passage citation tasks place relevant
evidence second. All targets are positive SFT demonstrations; this is not a reward
dataset, preference dataset, or collection of model errors. Do not add historical
evaluation outputs, answers, grades, or held-out paraphrases to the training file.

Do not tune hyperparameters after examining held-out model results and then claim
the same examples as untouched evaluation. Any future change needs a new data
version and a separately frozen test set. Forty examples are a small experiment,
not evidence of general capability or production readiness.
