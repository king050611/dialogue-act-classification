# Step 1 验收记录

日期：2026-11-14（Asia/Shanghai）

## 当前环境

- 使用电脑已有 Python 3.13.7：D:\工具\Python\python.exe。
- 项目 .venv 已由上述 Python 重建，仅安装下载程序依赖；精确版本见 requirements.txt。
- 使用电脑已有 VS Code 1.112.0：D:\工具\vscode\VSCode-win32-x64-1.112.0。
- 原有 Git 2.48.1.windows.1 可用，项目 Git 仓库已初始化。
- 此前额外添加的 .tools 已整体删除，包含 Python 3.11、便携 VS Code、扩展及其数据，共清理 1,318,026,586 字节。
- 临时安装下载包已清理。原有 Python、VS Code 安装均保留。

## 验收结果

- src、data/raw、data/processed、reports、tests 等项目目录齐全。
- 镜像 README、许可证证据、论文链接、仓库提交编号已记录。
- 默认固定提交：5214b2a66405abf87fd229e5c1007985501ffe3e。
- 三个 ZIP 已下载；CRC、必需成员、UTF-8、分隔符和文件行数检查通过。
- 使用现有 Python 重建环境后，--verify-only 再次通过，SHA-256 与原报告一致，退出码 0。
- pip check：No broken requirements found。
- 无效 ZIP 和缺失必需数据文件两种失败情况均被程序正确拒绝。

| 文件 | 字节数 | 对话/行为/情绪文件行数 | CRC |
| --- | ---: | --- | --- |
| train.zip | 1935190 | 11118 / 11118 / 11118 | 通过 |
| validation.zip | 180450 | 1000 / 1000 / 1000 | 通过 |
| test.zip | 178601 | 1000 / 1000 / 1000 | 通过 |

双击 验收Step1.bat 可离线验收；打开项目.bat 调用原有 VS Code。
完整校验摘要：dataset_source.json；运行日志：download.log。
当前完成 Step 1，未训练模型或编写 Step 2 数据加载器。
