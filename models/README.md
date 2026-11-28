# 模型文件

本目录保留模型参数和 SHA-256 清单，不包含 `.pt` 权重。当前仓库尚未提供预训练权重下载资源。运行应用可导入已有权重，或按 [复现说明](../docs/复现说明.md) 自行训练。

| 文件 | 用途 |
|---|---|
| `shiyun.pt` | 本地应用和 notebook 的最终联合模型 |
| `shiyun.mutation.json` | 固定的变异参数，与主模型配套 |
| `rnn.pt`、`lstm.pt` | 两个课程基线 |
| `shiyun_base.pt` | 写作预训练底座 |
| `shiyun_joint.pt` | 联合模型的阶段命名副本，与 `shiyun.pt` 内容相同 |
| `manifest.json` | 各权重的文件大小和 SHA-256 |

已有原实验权重时，在运行应用或 Notebook 前，将 `shiyun.pt` 放到本目录。可使用带校验的导入命令：

```sh
python scripts/import_models.py --source "/路径/已有模型目录"
```

重建 notebook 的构建脚本还会核对各对照模型，需导入全部权重：

```sh
python scripts/import_models.py --source "/路径/已有模型目录" --all
```

导入脚本仅接受与 `manifest.json` 一致的原实验权重。自行训练后的权重可直接通过应用参数加载：

```sh
python app.py --checkpoint results/reproduced_shiyun_joint/best.pt
```

自行训练的权重具有新的文件哈希，原实验的评估结果和重放记录对应清单中固定的模型。
