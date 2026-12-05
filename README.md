# Dialogue Act Classification（对话行为分类）

当前进度：**Step 1 — 项目初始化与数据集准备已完成**。

本项目的研究目标是比较不同模型的对话行为分类效果，并研究对话上下文的影响。第一步只准备工程环境和原始数据，尚未训练 SVM、LSTM 或 BERT，也没有分类准确率结果。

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

当前检查不等于逐条发言与标签对齐检查；这部分将在 Step 2 数据加载与探索中完成。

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

Step 2：实现 `data_loader.py`，逐行读取对话和标签，检查发言与标签对齐，观察四种 Dialogue Act，并统计样本和类别分布。本次仅完成 Step 1。
