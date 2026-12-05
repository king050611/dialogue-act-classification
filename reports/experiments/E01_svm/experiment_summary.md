# E01: SVM Context-free Baseline

## Objective

Establish a reproducible current-utterance baseline for comparison with future LSTM and BERT models.

## Dataset

DailyDialog mirror roskoN/dailydialog, commit `5214b2a66405abf87fd229e5c1007985501ffe3e`. Official splits are preserved. Counts, exact duplicate audits and plots are in ../../data/. Raw SHA-256 values are recorded in config.json. No samples are dropped. Internal labels: 0 Inform, 1 Question, 2 Directive, 3 Commissive.

## Methodology

Pipeline: current utterance → TF-IDF → LinearSVC. Only training text fits the vocabulary and IDF. No context, emotion, dialogue ID, position or historical labels are features. Tokenization retains single-character words, punctuation and contractions; the original pretokenized spaced contractions are preserved. No stop-word removal or manual classification rules are applied.

## Experimental Configuration

Date: 2026-12-05T22:47:39.171086+08:00. Python: 3.13.7. Seed: 42. Context window: 0.

Git base: `e539e78c14911778c8e508c757899aeef8e9e29c`; dirty=True. Exact executed source hashes and package versions are in config.json. The working source is included in this development branch; the commit SHA alone is not a complete source identifier when dirty is true.

The initial configuration C=1.0, ngram=(1,2), no class weighting is included in the search. All 12 configurations use the same training split. Selection uses validation Macro F1 only. Validation Macro F1 descending; exact ties: unigram before bigram, no class weights before balanced, lower C first.

Frozen selected configuration:

```json
{
  "C": 1.0,
  "ngram_range": [
    1,
    2
  ],
  "class_weight": "balanced",
  "lowercase": true,
  "min_df": 2,
  "max_df": 1.0,
  "max_features": null,
  "sublinear_tf": true,
  "stop_words": null,
  "random_state": 42,
  "max_iter": 10000,
  "token_pattern": "(?u)\\w+(?:['\u2019]\\w+)*|[^\\w\\s]"
}
```

Total search fit time: 122.606 s; selected fit time: 5.938 s. The selected fitted model is retained without refitting on validation. Configuration and model are saved before one final test prediction pass. Save/load equivalence is checked on every validation utterance.

## Results

### Validation search

| C | N-grams | Weight | Accuracy | Macro F1 | Fit seconds |
|---:|---|---|---:|---:|---:|
| 0.1 | (1, 1) | None | 0.746313 | 0.632642 | 3.064 |
| 0.1 | (1, 1) | balanced | 0.759945 | 0.703494 | 3.517 |
| 0.1 | (1, 2) | None | 0.772586 | 0.679299 | 3.211 |
| 0.1 | (1, 2) | balanced | 0.787830 | 0.737268 | 3.362 |
| 1.0 | (1, 1) | None | 0.752510 | 0.661476 | 5.396 |
| 1.0 | (1, 1) | balanced | 0.749783 | 0.697012 | 5.708 |
| 1.0 | (1, 2) | None | 0.785103 | 0.720272 | 5.038 |
| 1.0 | (1, 2) | balanced | 0.787334 | 0.742164 | 5.938 |
| 10.0 | (1, 1) | None | 0.733300 | 0.653388 | 12.228 |
| 10.0 | (1, 1) | balanced | 0.728467 | 0.679697 | 15.983 |
| 10.0 | (1, 2) | None | 0.761681 | 0.706814 | 27.003 |
| 10.0 | (1, 2) | balanced | 0.760193 | 0.714066 | 32.157 |

### Frozen model test evaluation

| Metric | Value |
|---|---:|
| accuracy | 0.810078 |
| macro_precision | 0.737776 |
| macro_recall | 0.742395 |
| macro_f1 | 0.740005 |
| micro_f1 | 0.810078 |
| weighted_f1 | 0.810507 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Inform | 0.852247 | 0.837295 | 0.844705 | 3534 |
| Question | 0.922049 | 0.936652 | 0.929293 | 2210 |
| Directive | 0.684169 | 0.683099 | 0.683634 | 1278 |
| Commissive | 0.492637 | 0.512535 | 0.502389 | 718 |

## Error Analysis

Largest directed error counts (true → predicted), computed from final test predictions:

- Inform → Commissive: 282 utterances.
- Commissive → Inform: 246 utterances.
- Inform → Directive: 237 utterances.
- Directive → Inform: 227 utterances.
- Directive → Question: 98 utterances.
- Question → Directive: 83 utterances.

Representative errors (first five in original test order, not hand-selected for model tuning):

- test_00001:3: "Weed ! You know ? Pot , Ganja , Mary Jane some chronic !"; true=Directive, predicted=Question.
- test_00001:5: "I also have blow if you prefer to do a few lines ."; true=Directive, predicted=Inform.
- test_00001:6: "No , I am ok , really ."; true=Commissive, predicted=Inform.
- test_00001:7: "Come on man ! I even got dope and acid ! Try some !"; true=Directive, predicted=Inform.
- test_00005:8: "Yes , I like travelling . I am young , and unmarried . It ’ s no problem for me to travel frequently ."; true=Inform, predicted=Commissive.

These counts describe observed confusions, not a causal diagnosis. Short replies may require conversational context; this hypothesis needs controlled context experiments. Full sample-aligned predictions are in predictions.csv.

## Limitations

Official cross-split exact duplicates are retained and may inflate scores; refer to the data audit for measured overlap. Near duplicates are not detected. A single fixed-seed 12-configuration search provides no confidence intervals. Sparse lexical features cannot directly represent dialogue context. Do not use these test results to select another configuration. Future LSTM work should reuse the label mapping, official splits, evaluation interface and prediction IDs, fit its vocabulary on train only, and select its hyperparameters on validation.

## Reproduction

From the project root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/validate_data.py
.\.venv\Scripts\python.exe scripts/train_svm.py
```

Re-running is an explicit reproduction of this experiment, not an opportunity to tune on test feedback. Use a new --output directory to retain the original evidence.
