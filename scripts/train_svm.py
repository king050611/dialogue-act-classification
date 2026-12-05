"""E01: choose among 12 configurations on validation, then evaluate test once."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from src.data import LABEL_NAMES, load_dataset
from src.evaluation import evaluate, save_results, write_csv
from src.models.svm import C_VALUES, NGRAM_VALUES, WEIGHT_VALUES, SVMConfig, build_pipeline, load_model, predict, save_model

ROOT = Path(__file__).resolve().parents[1]
TIE_RULE = "Validation Macro F1 descending; exact ties: unigram before bigram, no class weights before balanced, lower C first."


def run(output, artifacts):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(ROOT / "data/raw", ROOT / "reports/dataset_source.json")
    train, validation, test = (dataset[s] for s in ("train", "validation", "test"))
    train_text, train_labels = [s["text"] for s in train], [s["label"] for s in train]
    validation_text = [s["text"] for s in validation]
    results, best = [], None
    # 一旦出现未收敛则失败，不能把未完成优化的模型作为正常实验结果。
    warnings.filterwarnings("error", category=ConvergenceWarning)
    for C, ngram, weight in product(C_VALUES, NGRAM_VALUES, WEIGHT_VALUES):
        config = SVMConfig(C=C, ngram_range=ngram, class_weight=weight)
        pipeline = build_pipeline(config)
        start = perf_counter()
        pipeline.fit(train_text, train_labels)
        fit_seconds = perf_counter()-start
        metrics = evaluate([s["label"] for s in validation], predict(pipeline, validation_text), LABEL_NAMES)
        row = {"C": C, "ngram_range": str(ngram), "class_weight": str(weight),
               **{k: metrics[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "micro_f1", "weighted_f1")},
               "fit_seconds": fit_seconds, "features": len(pipeline.named_steps["tfidf"].vocabulary_)}
        results.append(row)
        # 只用验证集分数和预先声明的规则选择，不使用任何测试集指标。
        key = (-metrics["macro_f1"], ngram[1], weight is not None, C)
        if best is None or key < best[0]:
            best = (key, pipeline, config, metrics, row)
        print(f"{len(results):02d}/12 C={C} ngram={ngram} weight={weight}: validation macro F1={metrics['macro_f1']:.6f}", flush=True)
    write_csv(output / "validation_results.csv", results, list(results[0]))
    _, pipeline, config, validation_metrics, selected = best
    source = json.loads((ROOT / "reports/dataset_source.json").read_text(encoding="utf-8"))
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()
    files = [*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("tests/*.py"), ROOT/"requirements.txt"]
    metadata = {"experiment": "E01_svm", "name": "SVM Context-free Baseline", "dataset": "DailyDialog",
                "dataset_revision": source["revision"], "data_sha256": {f["filename"]: f["sha256"] for f in source["files"]},
                "git_commit_sha": git("rev-parse", "HEAD"), "git_branch": git("branch", "--show-current"),
                "git_dirty": bool(git("status", "--porcelain")),
                "source_sha256": {str(p.relative_to(ROOT)).replace('\\','/'): sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
                "random_seed": config.random_state, "context_window": 0, "python": platform.python_version(),
                "dependencies": {name: version(name) for name in ("scikit-learn", "numpy", "scipy", "matplotlib", "joblib")},
                "date": datetime.now().astimezone().isoformat(), "model": asdict(config), "selection_rule": TIE_RULE,
                "selection_metric": "validation macro F1", "selected_validation_metrics": validation_metrics,
                "search_fit_seconds": sum(r["fit_seconds"] for r in results), "selected_fit_seconds": selected["fit_seconds"],
                "training_policy": "Fit train only. Keep selected fitted pipeline; no train+validation refit.",
                "tokenization": "Regex retains one-character words, contractions and punctuation. Original spaced contractions are not reconstructed.",
                "feature_fit_split": "train", "configuration_frozen_before_test": True}
    # 先落盘冻结配置和模型，再执行测试集预测；不根据测试结果重新选参。
    (output / "config.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    model_path = artifacts / "model.joblib"
    save_model(model_path, pipeline, config, metadata)
    restored = load_model(model_path)["pipeline"]
    probe = validation_text
    if not np.array_equal(predict(pipeline, probe), predict(restored, probe)):
        raise RuntimeError("Save/load predictions disagree")
    predictions = predict(pipeline, [s["text"] for s in test])
    metrics = save_results(output, test, predictions, LABEL_NAMES)
    (output / "validation_metrics.json").write_text(json.dumps(validation_metrics, indent=2)+"\n", encoding="utf-8")
    (output / "run_verification.json").write_text(json.dumps({"save_load_equal": True, "probe_samples": len(probe),
        "test_evaluation_passes": 1, "total_seconds": perf_counter()-started}, indent=2)+"\n", encoding="utf-8")
    summary = make_summary(metadata, metrics, results, test, predictions)
    (output / "experiment_summary.md").write_text(summary, encoding="utf-8")
    print(json.dumps({k:metrics[k] for k in ('accuracy','macro_precision','macro_recall','macro_f1','weighted_f1')}, indent=2), flush=True)


def make_summary(config, metrics, rows, samples, predictions):
    errors = Counter((s["label"], int(p)) for s,p in zip(samples,predictions) if s["label"] != p)
    lines = ["# E01: SVM Context-free Baseline", "", "## Objective", "",
             "Establish a reproducible current-utterance baseline for comparison with future LSTM and BERT models.", "",
             "## Dataset", "", f"DailyDialog mirror roskoN/dailydialog, commit `{config['dataset_revision']}`. "
             "Official splits are preserved. Counts, exact duplicate audits and plots are in ../../data/. "
             "Raw SHA-256 values are recorded in config.json. No samples are dropped. Internal labels: 0 Inform, 1 Question, 2 Directive, 3 Commissive.", "",
             "## Methodology", "", "Pipeline: current utterance → TF-IDF → LinearSVC. Only training text fits the vocabulary and IDF. "
             "No context, emotion, dialogue ID, position or historical labels are features. "
             "Tokenization retains single-character words, punctuation and contractions; the original pretokenized spaced contractions are preserved. "
             "No stop-word removal or manual classification rules are applied.", "",
             "## Experimental Configuration", "", f"Date: {config['date']}. Python: {config['python']}. Seed: 42. Context window: 0.", "",
             f"Git base: `{config['git_commit_sha']}`; dirty={config['git_dirty']}. Exact executed source hashes and package versions are in config.json. "
             "The working source is included in this development branch; the commit SHA alone is not a complete source identifier when dirty is true.", "",
             "The initial configuration C=1.0, ngram=(1,2), no class weighting is included in the search. "
             "All 12 configurations use the same training split. Selection uses validation Macro F1 only. " + TIE_RULE,
             "", "Frozen selected configuration:", "", "```json", json.dumps(config["model"], indent=2), "```", "",
             f"Total search fit time: {config['search_fit_seconds']:.3f} s; selected fit time: {config['selected_fit_seconds']:.3f} s. "
             "The selected fitted model is retained without refitting on validation. Configuration and model are saved before one final test prediction pass. "
             "Save/load equivalence is checked on every validation utterance.", "", "## Results", "",
             "### Validation search", "", "| C | N-grams | Weight | Accuracy | Macro F1 | Fit seconds |", "|---:|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['C']} | {row['ngram_range']} | {row['class_weight']} | {row['accuracy']:.6f} | {row['macro_f1']:.6f} | {row['fit_seconds']:.3f} |")
    lines += ["", "### Frozen model test evaluation", "", "| Metric | Value |", "|---|---:|"]
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "micro_f1", "weighted_f1"):
        lines.append(f"| {key} | {metrics[key]:.6f} |")
    lines += ["", "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for name in LABEL_NAMES:
        r = metrics["classification_report"][name]
        lines.append(f"| {name} | {r['precision']:.6f} | {r['recall']:.6f} | {r['f1-score']:.6f} | {int(r['support'])} |")
    lines += ["", "## Error Analysis", "", "Largest directed error counts (true → predicted), computed from final test predictions:", ""]
    for (true, pred), count in errors.most_common(6):
        lines.append(f"- {LABEL_NAMES[true]} → {LABEL_NAMES[pred]}: {count} utterances.")
    lines += ["", "Representative errors (first five in original test order, not hand-selected for model tuning):", ""]
    for s,p in [(s,p) for s,p in zip(samples,predictions) if s["label"] != p][:5]:
        lines.append(f"- {s['dialogue_id']}:{s['utterance_id']}: {json.dumps(s['text'], ensure_ascii=False)}; true={LABEL_NAMES[s['label']]}, predicted={LABEL_NAMES[int(p)]}.")
    lines += ["", "These counts describe observed confusions, not a causal diagnosis. "
              "Short replies may require conversational context; this hypothesis needs controlled context experiments. "
              "Full sample-aligned predictions are in predictions.csv.", "", "## Limitations", "",
              "Official cross-split exact duplicates are retained and may inflate scores; refer to the data audit for measured overlap. "
              "Near duplicates are not detected. A single fixed-seed 12-configuration search provides no confidence intervals. "
              "Sparse lexical features cannot directly represent dialogue context. "
              "Do not use these test results to select another configuration. "
              "Future LSTM work should reuse the label mapping, official splits, evaluation interface and prediction IDs, "
              "fit its vocabulary on train only, and select its hyperparameters on validation.", "",
              "## Reproduction", "", "From the project root:", "", "```powershell",
              ".\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v",
              ".\\.venv\\Scripts\\python.exe scripts/validate_data.py",
              ".\\.venv\\Scripts\\python.exe scripts/train_svm.py", "```", "",
              "Re-running is an explicit reproduction of this experiment, not an opportunity to tune on test feedback. "
              "Use a new --output directory to retain the original evidence."]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"reports/experiments/E01_svm")
    parser.add_argument("--artifacts", type=Path, default=ROOT/"artifacts/svm")
    args = parser.parse_args()
    run(args.output, args.artifacts)
