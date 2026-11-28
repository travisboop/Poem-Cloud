# 数据文件

本目录包含 `corpus_manifest.json`、`vocab.json` 和 `raw/LICENSE`。已执行的 Notebook、离线展示和模型推理均不需要完整训练语料。

重新训练或重新评估需要 `train.npz`、`valid.npz`、`test.npz` 和相同词表。在项目根目录运行以下命令，从固定版本重建完整语料：

```sh
python scripts/prepare_corpus.py --output data
```

下载和清洗约 31 万条原始记录需要网络及磁盘空间。版本、过滤规则、逐文件 SHA-256 和最终划分统计均在 `corpus_manifest.json` 中。完整语料由 `.gitignore` 排除。

已有完整语料时，可通过训练或评估脚本的 `--data "/路径/完整语料"` 参数指定目录。Notebook 的完整训练开关读取 `SHIYUN_DATA` 环境变量，例如：

```sh
SHIYUN_DATA="/路径/完整语料" python scripts/execute_notebook.py
```

这条命令只有在 Notebook 中将 `RUN_FULL_TRAIN` 改为 `True` 后才会启动训练。
