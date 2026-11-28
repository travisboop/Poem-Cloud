# 模型文件

本目录保留模型参数和 SHA-256 清单，已训练的 `shiyun.pt` 发布在 [models-v1 Release](https://github.com/travisboop/Poem-Cloud/releases/tag/models-v1)。[一行安装](../docs/一行安装.md) 会自动下载并校验它，无需重新训练。

手动运行源码时，将 Release 中的 `shiyun.pt` 下载到本目录后运行 `python scripts/verify_files.py` 校验。文件大小为 31,324,822 字节，SHA-256 为 `bf4b3e8a299ef58ee0de5593cff66fe297bd82b353eb794a2cc98e207058776f`。对照模型不用于网页推理，仍按下方说明从原实验目录导入。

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
