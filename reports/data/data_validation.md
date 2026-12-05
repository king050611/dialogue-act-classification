# DailyDialog 数据层验收报告

## 原有问题与本轮处理

原项目仅检查 ZIP、UTF-8 和对话行数，未实现逐句预处理、标签映射、对齐与泄漏检查。本轮新增严格解析器和唯一标签映射，不覆盖原下载接口；未发现已存在的错误映射或随机重划分逻辑。

内部标签为 0 Inform、1 Question、2 Directive、3 Commissive，对应原始标签 1–4。dialogue_id 含官方 split 和原文件 1-based 行号；utterance_id 从 1 开始。仅去除分隔符边界空白，不改写大小写、标点、缩写或原始文本内部空白。

三份 ZIP 的 SHA-256 与原来源报告一致；CRC、对话/行为/情绪数量、标签范围、空文本和顺序检查通过。异常时携带 split、原始行号抛错，停止运行；不会跳过样本。

## 真实统计

| Split | Dialogues | Utterances | Mean sentence tokens | Mean/min/max dialogue length | Anomalies | Duplicate utterance excess | Duplicate dialogue excess |
|---|---:|---:|---:|---|---:|---:|---:|
| train | 11118 | 87170 | 13.606 | 7.840/2/35 | 0 | 14914 | 569 |
| validation | 1000 | 8069 | 13.500 | 8.069/2/31 | 0 | 425 | 5 |
| test | 1000 | 7740 | 13.777 | 7.740/2/26 | 0 | 285 | 4 |

句长按空白分词计数，包含原数据中独立标点 token；完整句长直方计数见 statistics.json。

| Split | Class | Count | Proportion |
|---|---|---:|---:|
| train | Inform | 39873 | 45.74% |
| train | Question | 24974 | 28.65% |
| train | Directive | 14242 | 16.34% |
| train | Commissive | 8081 | 9.27% |
| validation | Inform | 3125 | 38.73% |
| validation | Question | 2244 | 27.81% |
| validation | Directive | 1775 | 22.00% |
| validation | Commissive | 925 | 11.46% |
| test | Inform | 3534 | 45.66% |
| test | Question | 2210 | 28.55% |
| test | Directive | 1278 | 16.51% |
| test | Commissive | 718 | 9.28% |

## 数据泄漏与重复

同一原始行只在其官方 split 中读取，split 前缀 ID 无交集。完整重复对话按有序文本序列匹配，不以 ID 或标签匹配。单句按边界空白去除后的文本精确匹配。重复超额数为总数减去唯一数；跨集报告分别列出共享唯一项和两侧涉及次数。

```json
{
  "train--validation": {
    "shared_unique_utterances": 1737,
    "utterance_occurrences": {
      "train": 5737,
      "validation": 2105
    },
    "shared_unique_dialogues": 68,
    "dialogue_occurrences": {
      "train": 71,
      "validation": 69
    }
  },
  "train--test": {
    "shared_unique_utterances": 1804,
    "utterance_occurrences": {
      "train": 5825,
      "test": 2054
    },
    "shared_unique_dialogues": 92,
    "dialogue_occurrences": {
      "train": 101,
      "test": 93
    }
  },
  "validation--test": {
    "shared_unique_utterances": 258,
    "utterance_occurrences": {
      "validation": 536,
      "test": 441
    },
    "shared_unique_dialogues": 4,
    "dialogue_occurrences": {
      "validation": 4,
      "test": 4
    }
  }
}
```

官方数据自身的重复可能使评估偏乐观，且常用短句可能有多种标签；本轮保留全部官方划分，不移除或重新分配样本。仅检测精确重复，未检测语义或近似重复。

模型仅将训练集 text 与 label 传入 fit；TF-IDF 不接触验证/测试文本的拟合。验证集仅用于选参，测试集仅在配置冻结后预测。对话 ID、位置、情绪及历史真实标签均不进入特征。

预处理 JSONL 可由 validate_data.py 重新生成；写出后逐行回读与原加载结果比对。

## 验证与复现

`python scripts/validate_data.py`；`python -m unittest discover -s tests -v`。

图表：class_distribution.png、sentence_lengths.png。
