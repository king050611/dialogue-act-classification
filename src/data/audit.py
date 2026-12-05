"""Descriptive statistics and exact-duplicate audits; never change official splits."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import statistics

from . import LABEL_NAMES, SPLITS


def summarize(dataset):
    result = {"splits": {}, "cross_split_duplicates": {},
              "duplicate_definition": "Exact text after delimiter-boundary whitespace stripping; case/punctuation preserved. Dialogue key is the ordered text tuple, independent of labels.",
              "sentence_length_unit": "Whitespace-separated tokens, including punctuation tokens in the original dataset"}
    text_counts, dialogue_counts = {}, {}
    for split, samples in dataset.items():
        groups = defaultdict(list)
        for sample in samples:
            if sample["split"] != split:
                raise ValueError("Sample assigned to wrong split")
            groups[sample["dialogue_id"]].append(sample)
        for dialogue in groups.values():
            if [s["utterance_id"] for s in dialogue] != list(range(1, len(dialogue)+1)):
                raise ValueError("Dialogue order is not consecutive")
        text_counts[split] = Counter(s["text"] for s in samples)
        dialogue_counts[split] = Counter(tuple(s["text"] for s in g) for g in groups.values())
        sentence_lengths = [len(s["text"].split()) for s in samples]
        dialogue_lengths = [len(g) for g in groups.values()]
        labels = Counter(s["label"] for s in samples)
        result["splits"][split] = {
            "dialogues": len(groups), "utterances": len(samples), "anomalies": 0,
            "class_distribution": {name: {"count": labels[i], "proportion": labels[i]/len(samples)} for i, name in enumerate(LABEL_NAMES)},
            "sentence_length": {"mean": statistics.mean(sentence_lengths), "min": min(sentence_lengths), "max": max(sentence_lengths),
                                "histogram": dict(sorted(Counter(sentence_lengths).items()))},
            "dialogue_length": {"mean": statistics.mean(dialogue_lengths), "min": min(dialogue_lengths), "max": max(dialogue_lengths)},
            "duplicate_utterance_excess": sum(v-1 for v in text_counts[split].values()),
            "duplicate_dialogue_excess": sum(v-1 for v in dialogue_counts[split].values())}
    ids = [{s["dialogue_id"] for s in dataset[split]} for split in SPLITS]
    result["dialogue_id_overlap"] = sum(len(a & b) for a, b in combinations(ids, 2))
    if result["dialogue_id_overlap"]:
        raise ValueError("Dialogue identifiers cross splits")
    for a, b in combinations(SPLITS, 2):
        common_text = text_counts[a].keys() & text_counts[b].keys()
        common_dialogue = dialogue_counts[a].keys() & dialogue_counts[b].keys()
        result["cross_split_duplicates"][f"{a}--{b}"] = {
            "shared_unique_utterances": len(common_text),
            "utterance_occurrences": {s: sum(text_counts[s][t] for t in common_text) for s in (a,b)},
            "shared_unique_dialogues": len(common_dialogue),
            "dialogue_occurrences": {s: sum(dialogue_counts[s][t] for t in common_dialogue) for s in (a,b)}}
    return result


def write_audit(dataset, output_dir):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    result = summarize(dataset)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "statistics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    x = np.arange(4)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, split in zip(axes, SPLITS):
        counts = [result["splits"][split]["class_distribution"][name]["count"] for name in LABEL_NAMES]
        ax.bar(x, counts)
        ax.set(xticks=x, xticklabels=LABEL_NAMES, title=split, ylabel="Utterances")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, split in zip(axes, SPLITS):
        lengths = [len(s["text"].split()) for s in dataset[split]]
        ax.hist(lengths, bins=40)
        ax.set(title=split, xlabel="Whitespace tokens per utterance", ylabel="Utterances", yscale="log")
    fig.tight_layout()
    fig.savefig(output_dir / "sentence_lengths.png", dpi=160)
    plt.close(fig)
    lines = ["# DailyDialog 数据层验收报告", "", "## 原有问题与本轮处理", "",
             "原项目仅检查 ZIP、UTF-8 和对话行数，未实现逐句预处理、标签映射、对齐与泄漏检查。"
             "本轮新增严格解析器和唯一标签映射，不覆盖原下载接口；未发现已存在的错误映射或随机重划分逻辑。", "",
             "内部标签为 0 Inform、1 Question、2 Directive、3 Commissive，对应原始标签 1–4。"
             "dialogue_id 含官方 split 和原文件 1-based 行号；utterance_id 从 1 开始。"
             "仅去除分隔符边界空白，不改写大小写、标点、缩写或原始文本内部空白。", "",
             "三份 ZIP 的 SHA-256 与原来源报告一致；CRC、对话/行为/情绪数量、标签范围、空文本和顺序检查通过。"
             "异常时携带 split、原始行号抛错，停止运行；不会跳过样本。", "",
             "## 真实统计", "", "| Split | Dialogues | Utterances | Mean sentence tokens | Mean/min/max dialogue length | Anomalies | Duplicate utterance excess | Duplicate dialogue excess |",
             "|---|---:|---:|---:|---|---:|---:|---:|"]
    for split, s in result["splits"].items():
        d = s["dialogue_length"]
        lines.append(f"| {split} | {s['dialogues']} | {s['utterances']} | {s['sentence_length']['mean']:.3f} | {d['mean']:.3f}/{d['min']}/{d['max']} | {s['anomalies']} | {s['duplicate_utterance_excess']} | {s['duplicate_dialogue_excess']} |")
    lines += ["", "句长按空白分词计数，包含原数据中独立标点 token；完整句长直方计数见 statistics.json。", "", "| Split | Class | Count | Proportion |", "|---|---|---:|---:|"]
    for split, s in result["splits"].items():
        for name, item in s["class_distribution"].items():
            lines.append(f"| {split} | {name} | {item['count']} | {item['proportion']:.2%} |")
    lines += ["", "## 数据泄漏与重复", "", "同一原始行只在其官方 split 中读取，split 前缀 ID 无交集。完整重复对话按有序文本序列匹配，不以 ID 或标签匹配。"
              "单句按边界空白去除后的文本精确匹配。重复超额数为总数减去唯一数；跨集报告分别列出共享唯一项和两侧涉及次数。", "",
              "```json", json.dumps(result["cross_split_duplicates"], indent=2), "```", "",
              "官方数据自身的重复可能使评估偏乐观，且常用短句可能有多种标签；本轮保留全部官方划分，不移除或重新分配样本。"
              "仅检测精确重复，未检测语义或近似重复。", "",
              "模型仅将训练集 text 与 label 传入 fit；TF-IDF 不接触验证/测试文本的拟合。验证集仅用于选参，测试集仅在配置冻结后预测。"
              "对话 ID、位置、情绪及历史真实标签均不进入特征。", "",
              "预处理 JSONL 可由 validate_data.py 重新生成；写出后逐行回读与原加载结果比对。", "",
              "## 验证与复现", "", "`python scripts/validate_data.py`；`python -m unittest discover -s tests -v`。", "",
              "图表：class_distribution.png、sentence_lengths.png。"]
    (output_dir / "data_validation.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return result
