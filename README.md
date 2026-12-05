# Dialogue Act Classification（对话行为分类）

当前进度：**Stage 1 数据层验收与 Stage 2.1 SVM Context-free Baseline**。

本项目比较 SVM、LSTM 和 BERT 的对话行为分类效果，并研究上下文的影响。本轮补齐逐句数据层、统一评估和完整 SVM 实验，暂不实现 LSTM、BERT 或上下文模型。下方保留最初 Step 1 的准备记录。

## 本轮运行与复现

继续使用电脑已有 Python 3.13.7 和 VS Code；只在项目 `.venv` 安装所需依赖。在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/validate_data.py
.\.venv\Scripts\python.exe scripts/train_svm.py
.\.venv\Scripts\python.exe scripts/predict_svm.py "Can you help me?" "I promise I will come."
```

已有原始包时全程可离线运行；缺少原始包时先运行原有 `src/download_data.py`。`验收Step1.bat` 仍只进行最初的 ZIP 检查，完整数据层验收使用 `scripts/validate_data.py`。

数据加载保留官方三个 split，不重新随机划分。统一映射为原始标签 1→0 Inform、2→1 Question、3→2 Directive、4→3 Commissive。每条 JSONL 样本包含 `dialogue_id`、`utterance_id`、`text`、`label`、`split`；前两项分别包含 split/原始行号及 1-based 句子位置。只去除分隔符边界空白，保留原始大小写、标点、缩写和文本内部空白。空句、非法标签及数量不一致均抛错定位，不静默跳过。

`validate_data.py` 对原 ZIP 核验 SHA-256/CRC，检查文本/行为/情绪逐句对齐，生成 `data/processed/{train,validation,test}.jsonl` 并回读比对，同时输出精确重复、类别/长度统计和图表。训练脚本从同一严格原始加载接口读取，避免直接信任可能过期的预处理文件。

### 模块职责

| 文件 | 职责 |
|---|---|
| `src/data/__init__.py` | 唯一标签映射、严格解析、原始读取、JSONL 写出 |
| `src/data/audit.py` | 真实统计、官方划分重复审计、数据报告及分布图 |
| `src/models/svm.py` | 集中超参数、TF-IDF/LinearSVC Pipeline、保存加载和预测 |
| `src/evaluation/__init__.py` | 通用指标、JSON/CSV 与逐样本预测导出 |
| `src/evaluation/plots.py` | 混淆矩阵 PNG；与数值评估分离 |
| `scripts/validate_data.py` | 数据层验收入口 |
| `scripts/train_svm.py` | 12 组验证实验、冻结配置、一次测试评估 |
| `scripts/predict_svm.py` | 加载已有模型推理 |
| `tests/test_*.py` | 数据、评估与模型的行为测试 |

### 模型与指标

严格无上下文：只用当前句子的 text；不输入对话 ID、位置、情绪或历史标签。TF-IDF 只在 train 上拟合；验证/测试仅 transform/predict。单一 Pipeline 保存特征与分类器，joblib 同时保存映射、配置与版本信息。只加载本地可信模型文件。

初始配置为 C=1.0、(1,2) n-grams、无类别权重，包含在 12 组搜索内。搜索 C={0.1,1,10} × n-grams={(1,1),(1,2)} × weight={None,balanced}，以验证 Macro F1 最大者为准。同分优先 unigram、无类别权重、较小 C。选定模型保留 train-only 拟合状态，不合并验证集重训。先保存冻结配置与模型，再进行一次最终测试预测。

TF-IDF 默认分词会丢弃单字符和标点。本轮使用 `\w+(?:['’]\w+)*|[^\w\s]` 保留单字符、缩写和标点，不移除停用词；原数据的带空格缩写不进行人工拼接。其余参数集中定义在 SVMConfig，保持计划给定值。

评估主指标为 **Macro F1**，辅助指标为 Accuracy、Weighted F1。统一输出 Macro Precision/Recall、Micro F1、四类 Precision/Recall/F1/Support 和 4×4 混淆矩阵，即使某类未被预测也保留结果，零分母置 0。

### 成果位置

2026-12-05 完整 E01 已运行：12 组验证实验完成，最佳验证 Macro F1 为 **0.742164**，选中 C=1.0、(1,2) n-grams、balanced。最终测试 Accuracy=**0.810078**、Macro Precision=**0.737776**、Macro Recall=**0.742395**、Macro F1=**0.740005**、Weighted F1=**0.810507**。17 项测试通过，全部 8,069 条验证样本保存/加载预测一致。完整数值以 JSON/CSV 为准。

- 数据报告、完整统计及两张分布图：`reports/data/`。
- 英文实验报告：`reports/experiments/E01_svm/experiment_summary.md`。
- 12 组结果：`reports/experiments/E01_svm/validation_results.csv`。
- 冻结配置、数据/源码 SHA-256、Git 基础提交及 dirty 状态、依赖与计时：`config.json`。
- 最终测试指标、逐类报告、逐句预测、混淆矩阵：同目录的 `metrics.json`、`classification_report.csv`、`predictions.csv`、`confusion_matrix.png`。
- 保存前后验证集预测一致性证据：`run_verification.json`。
- 已拟合模型：`artifacts/svm/model.joblib`；模型权重、预处理数据、虚拟环境和绘图缓存已忽略，不直接纳入 Git。

复现实验将重新进行 12 组训练和最终测试评估。需要保留原结果时使用新路径：

```powershell
.\.venv\Scripts\python.exe scripts/train_svm.py --output reports/experiments/E01_reproduction --artifacts artifacts/svm_reproduction
```

**数据局限：**官方数据存在跨集精确重复对话，未擅自去重；数据报告分别统计单句和完整对话重叠。这可能使分数偏乐观，未覆盖语义近似重复。

## Step 1 初始准备记录

## 第一步做了什么

1. 创建独立项目目录，建立代码、原始数据、预处理数据、报告和测试目录。
2. 使用电脑已有的 Python 3.13.7 创建项目虚拟环境 `.venv`，安装 `huggingface_hub` 及其依赖，并将版本保存到 `requirements.txt`。
3. 使用电脑已有的 VS Code 和 Git，配置项目解释器并初始化 Git 仓库。没有保留额外安装的 Python 或编辑器。
4. 编写 `src/download_data.py`，通过 Hugging Face API 获取固定版本的数据并自动创建保存目录。
5. 下载 DailyDialog 的 `train.zip`、`validation.zip` 和 `test.zip`，保留原始压缩包。
6. 检查三个 ZIP 的 CRC、内部文件名、UTF-8 可读性、对话分隔符及文件行数，保存每个 ZIP 的 SHA-256 校验值。
7. 保存数据来源、许可证证据、仓库提交编号、运行日志和验收记录，并实际完成下载复跑与离线复验。

与原计划的环境差异：使用你已有的 **Python 3.13.7**，而非额外安装 Python 3.11；当前 Step 1 已在此环境下验证通过。后续选择模型依赖时再检查兼容性。

## 现在怎么使用

### 方式一：双击运行

在项目文件夹中：

- 双击 **打开项目.bat**：用你电脑已有的 VS Code 打开项目。
- 双击 **验收Step1.bat**：离线检查三个数据包，不会重新下载；执行结束后窗口保留，方便查看输出。

验收成功时，三个文件都会输出 `Verified`，最后显示：

```text
All files downloaded and verified!
```

这里的成功提示也用于离线复验，表示现有数据全部通过检查。

### 方式二：在 PowerShell 中运行

先进入项目目录：

```powershell
cd 'D:\workstudy\大四\毕业论文\dialogue-act-classification'
```

检查项目 Python，并离线验收：

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe src/download_data.py --verify-only
```

需要重新获取数据时，运行：

```powershell
.\.venv\Scripts\python.exe src/download_data.py
```

下载命令需要联网，已有有效缓存时会复用缓存。公开数据无需账户或 token。日常使用不需要重新创建环境、重新安装依赖或每次下载数据。

以上命令直接调用项目虚拟环境，**无需激活环境**。在 VS Code 中运行代码时，请选择项目的 `.venv\Scripts\python.exe`；项目配置已提供该解释器路径。

程序成功返回退出码 0；失败返回退出码 1，错误保存在 `reports/download.log`。离线验收依赖已有的三个 ZIP 和 `reports/dataset_source.json`；缺少它们时先运行联网下载命令。

## 文件放在哪里、有什么用

```text
 dialogue-act-classification/
 ├── .venv/                       项目隔离环境和必要依赖
 ├── .vscode/settings.json         VS Code 项目解释器配置
 ├── data/
 │   ├── raw/                     三个原始 ZIP 和下载缓存
 │   └── processed/               留给后续预处理结果
 ├── src/
 │   └── download_data.py          下载和验证程序
 ├── reports/
 │   ├── dataset_source.json       来源、提交编号、大小、SHA-256、文件清单
 │   ├── download.log              下载与验收运行日志
 │   ├── step1_acceptance.md       第一步验收记录
 │   ├── source_README.md          数据镜像说明与许可证证据副本
 │   └── source_loader.py.txt      数据镜像加载脚本参考副本
 ├── tests/                       留给后续测试
 ├── requirements.txt             当前依赖及精确版本
 ├── .gitignore                   忽略虚拟环境、原始和预处理数据等
 ├── 打开项目.bat                  调用电脑已有 VS Code
 ├── 验收Step1.bat                 离线验收入口
 └── README.md                    项目说明与使用方法
```

`.venv` 是基于已有 Python 创建的项目隔离环境，用来隔离论文项目依赖。重复添加的 `.tools`（Python 3.11、便携 VS Code 及其扩展）已删除。

## 数据与实际验收结果

| 数据文件 | 对话行数 | 用途 | 验收结果 |
| --- | ---: | --- | --- |
| `data/raw/train.zip` | 11,118 | 后续训练模型 | 通过 |
| `data/raw/validation.zip` | 1,000 | 选择超参数和模型 | 通过 |
| `data/raw/test.zip` | 1,000 | 最终评估 | 通过 |

每个 ZIP 均包含对话文本、对话行为标签和情绪标签三个文件，三者行数一致；对话文件中的发言使用 `__eou__` 分隔。表中数量是**对话行数**，不是发言数量。

已实际通过：ZIP CRC、必需成员、UTF-8 解码、分隔符、预期行数、离线 SHA-256 比对，以及 `pip check` 依赖检查。无效 ZIP 和缺失必需文件会被程序拒绝。

最初 Step 1 的 ZIP 检查不包含逐句对齐；本轮新增的 `validate_data.py` 已补齐逐句对齐检查。

## 数据来源与版本

- 数据集：DailyDialog。
- 原始论文：Li et al., 2017，*DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset*，IJCNLP，986–995。[论文页面](https://aclanthology.org/I17-1099/)。
- 实际下载镜像：[roskoN/dailydialog](https://huggingface.co/datasets/roskoN/dailydialog)。
- 固定提交：`5214b2a66405abf87fd229e5c1007985501ffe3e`。
- 访问日期：2026-11-14（Asia/Shanghai）。
- 镜像声明的许可证：CC BY-NC-SA 4.0；证据见 `reports/source_README.md`，来源链接见 `reports/dataset_source.json`。

默认下载固定提交，不随 `main` 更新。需要主动切换版本时可使用 `--revision <提交编号>`，成功后来源报告会记录实际提交和新的校验结果；论文实验期间应保持版本一致。

## 当前环境及重建方法

| 项目 | 当前使用 |
| --- | --- |
| Python | 原有 `D:\工具\Python\python.exe`，3.13.7 |
| 项目解释器 | `.venv\Scripts\python.exe` |
| VS Code | 原有 `D:\工具\vscode\VSCode-win32-x64-1.112.0` |
| Git | 原有 2.48.1.windows.1 |
| Python 依赖 | `requirements.txt` |

**只有环境丢失或项目移动后才需要重建**，日常使用直接运行前面的命令。

虚拟环境包含绝对路径。若移动了项目，先移除失效的 `.venv`，再在新项目根目录执行：

```powershell
& 'D:\工具\Python\python.exe' -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/download_data.py --verify-only
```

若数据或来源报告也丢失，将最后一条改为联网下载命令。换电脑时，请将 Python 路径替换为那台电脑上已有的 Python；若 VS Code 安装路径改变，也需要更新 `打开项目.bat`。

## 下一步

下一阶段开发 LSTM：复用现有标签映射、官方划分和统一评估，词表仅由训练集拟合，验证集选参。先完成无上下文 LSTM 以公平比较，再设计上下文实验；测试集不参与调参。当前尚未实现 LSTM、BERT 或上下文模型。
