# 实验与执行记录

- `frozen_models.json`：原实验测试前冻结的模型、数据版本和评估协议。内含当时源码哈希，保留历史身份。
- `cloud_replay.json`：默认诗云 39 条父子边的已有重放结果。
- `notebook_execution.json`：当前 notebook 从头执行后的回执，由 `scripts/execute_notebook.py` 生成。

当前发布文件的校验使用根目录的 [FILE_MANIFEST.json](../FILE_MANIFEST.json)，运行 `python scripts/verify_files.py` 可核对文件内容。以上记录保留原实验及 Notebook 执行时的身份。
