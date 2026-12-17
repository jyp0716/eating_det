# 模型与权重

仓库不提交权重、特征、视频和 RKNN 模型，只保留代码、配置和评测结果。推荐目录结构：

```text
models/
  siglip2_base_384/               # SigLIP2-base-patch16-384 完整权重（视觉塔 93.18M）
  siglip2_so400m_384/             # SigLIP2-so400m-patch14-384 完整权重（视觉塔 428.23M）
  siglip2_tcn_base384_e120/       # base e120 / 421 的 13 个 head_*.pt（768 维）
  siglip2_tcn_421/                # so400m e60 / 421 的 13 个 head_*.pt（1152 维）
artifacts/
  vision_base_384.onnx            # 356 MB，输出 768 维
  vision_base_384.rknn            # 188 MB，RK3588 FP16
  tcn_heads_base_e120.npz         # 45 MB，板端 numpy TCN 权重
```

## 视觉塔

| 本地目录 | Hugging Face | 视觉塔参数 | 说明 |
|---|---|---:|---|
| `siglip2_base_384/` | `google/siglip2-base-patch16-384` | 93.18M | 12 层，hidden 768，输入 384 |
| `siglip2_so400m_384/` | `google/siglip2-so400m-patch14-384` | 428.23M | 27 层，hidden 1152，输入 384 |

只使用视觉塔；完整 checkpoint 约 1.50 GB / 4.54 GB，文本塔不参与推理。`export_vision_onnx.py` 和 `webdemo/server.py` 会从目录里的 `config.json`、`preprocessor_config.json` 和 `model.safetensors` 加载。

如果模型下载受限，可从 Hugging Face 镜像（例如 `hf-mirror.com`）获取同版本文件并保持目录结构。

## TCN 头

每个模型有 13 个文件：`head_base_0.pt`、`head_pseudo_{0,1,2}.pt`、`head_rich_{0,1,2}.pt`、`head_mil07_{0,1,2}.pt`、`head_mil05_{0,1,2}.pt`。训练方法见 [training/README.md](../training/README.md)；权重由训练过程生成，仓库不提供直接下载。

导出板端 numpy 权重：

```bash
python scripts/export_tcn_numpy.py \
  --model-dir models/siglip2_tcn_base384_e120 \
  --out artifacts/tcn_heads_base_e120.npz
```

## 评测与实验文件

- `experiments/base_epochs/`：base e60/e100/e120 与 400M 的 `eval_ap_*.json`、`sweep_*.json`、`train.log`
- `experiments/rk_base_export/`：base RKNN 板端报告、转换报告
- `experiments/rk400m_export/`：400M RKNN 板端报告和导出校验
- 页面和训练脚本的评测指标来自这些 JSON；`train.log` 是每个 epoch 的 loss 和验证帧 AP

## 不提交的大文件

`*.pt`、`*.safetensors`、`*.onnx`、`*.rknn`、`*.npz`、`*.npy`、视频和 Ego4D 数据都在 `.gitignore` 中。板端部署前需要把 RKNN、TCN numpy 和夹具放到 `/opt/rk_eating/`，步骤见 [docs/RK3588_DEPLOY.md](../docs/RK3588_DEPLOY.md)。
