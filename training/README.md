# 训练与评测流程

数据使用 Ego4D 421 个视频，2 fps 抽帧。train 295 / val 63 / test 63，共 1,222,637 帧；test 有 236 个合并 GT 事件。数据与特征不随仓库分发，按 `scripts/prepare_siglip2_tcn_data.py` 和项目的数据说明准备。

## 流程

1. **视觉特征**：冻结 SigLIP2 视觉塔，对 2 fps 帧提取 `pooler_output`。
   - so400m：1152 维，见 `scripts/siglip2_tcn_reproduce.py extract`
   - base-384：768 维，见下面的 base 适配
2. **TCN 训练**：每个模型训练 13 个 head：`base` 1 个、`pseudo` 3 个、`rich` 3 个、`mil07` 3 个、`mil05` 3 个；按验证帧 AP 保留各 head 最佳 checkpoint。
3. **集成与后处理**：default 集成使用 pseudo×3、rich×3、mil07×3，权重 `[1,1,1,1,1,1,2,2,2] / 12`；sensitive 使用 mil05。MA9 平滑 + 滞回，`low` 取 `high / 2`。
4. **评测**：replay → `eval_ensemble.py`（帧 AP / AUC）→ `sweep_thresholds.py`（事件召回、误报、p90、覆盖率）。

## base-384 适配

base 实验使用 `siglip2_tcn_base.py`，由 `scripts/siglip2_tcn_reproduce.py` 复制后修改。这个 base 专用文件没有单独保留在仓库里，复现时在原脚本上做以下改动：

- 常量：`FPS, DIM, LOOK = 2, 768, 4`（原 so400m 是 1152 维）
- 新增 `--uids-file` 参数，用于按视频 UID 文件分片并行抽特征
- 训练命令保持 `--boundary-ignore outside`

抽特征时按帧数把 376 个剩余视频均衡分到 6 个进程，单进程大致为：

```bash
python -u ../siglip2_tcn_base.py extract \
  --work . \
  --raw <ego4d-video-dir> \
  --checkpoint <siglip2-base-patch16-384-dir> \
  --uids-file uids_0.txt \
  --device cuda --batch 32 --preprocess-workers 3 --prefetch 4
```

训练 60、100、120 epoch 使用三个独立工作目录，共用同一份 `feats/`：

```bash
python -u ../siglip2_tcn_base.py train \
  --work . --device cuda --epochs 120 --boundary-ignore outside
```

三组并行在单张 A10 上完成；训练约 24 到 38 分钟一组。base e120 的 13 个 head 和 e60/e100 的 head checkpoint 均保存在训练服务器的工作目录，不随仓库提交。

## 评测命令

```bash
python -u scripts/siglip2_tcn_reproduce.py replay \
  --work <work-dir> --device cuda --eval-split val
python -u scripts/siglip2_tcn_reproduce.py replay \
  --work <work-dir> --device cuda --eval-split test

python scripts/eval_ensemble.py \
  --work <work-dir> --eval-split test --out eval_ap_test.json

python scripts/sweep_thresholds.py \
  --work <work-dir> --eval-split test --profile default \
  --out sweep_test_default.json
python scripts/sweep_thresholds.py \
  --work <work-dir> --eval-split test --profile sensitive \
  --out sweep_test_sensitive.json
```

`<work-dir>` 需要包含 `feats/`、`segments.json`、`segments_ext.json` 和 `head_*.pt`。base e60/e100/e120 的评测结果在 `experiments/base_epochs/`，汇总见 [docs/EXPERIMENTS_BASE.md](../docs/EXPERIMENTS_BASE.md)。

## 结果摘要

| 模型 | default 帧 AP | sensitive 帧 AP | default AUC | default 召回 / 误报/h | sensitive 召回 / 误报/h |
|---|---:|---:|---:|---|---|
| so400m e60 | 0.3634 | 0.3947 | 0.8965 | 0.564 / 3.42 | 0.703 / 8.43 |
| base e60 | 0.3152 | 0.3622 | 0.8772 | 0.517 / 2.49 | 0.686 / 9.06 |
| base e100 | 0.3014 | 0.3587 | 0.8791 | 0.394 / 1.48 | 0.614 / 6.53 |
| base e120 | 0.3392 | 0.3738 | 0.8813 | 0.470 / 2.28 | 0.619 / 7.12 |

base e120 当前默认 `default` profile、EMA、alpha 0.20、`high=0.90`、`low=0.70`，优先压低虚警并改善响应；平滑方式可在 MA9 和 EMA 间切换，alpha 范围 0.10 到 0.50。`0.75/0.375` 是之前的均衡参考档。完整对比、收敛曲线说明和推荐档位见 [docs/EXPERIMENTS_BASE.md](../docs/EXPERIMENTS_BASE.md)。

## 导出

- ONNX / RKNN：`scripts/export_vision_onnx.py`、`scripts/export_tcn_numpy.py`、`scripts/convert_rknn.py`
- 板端服务：`scripts/board_server.py`
- 板端评估：`scripts/board_rknn_eval.py`
- 步骤与结果：`docs/RK3588_DEPLOY.md`

## 实验环境

- 训练：单卡 NVIDIA A10 23GB，16 核，58GB 内存；PyTorch CUDA，`mer` conda 环境
- Web demo：macOS Apple Silicon MPS 或 Linux CPU，`.venv` 安装 `requirements.txt`
- 板端：ATK-DLRK3588，RKNN Runtime 2.5.0，numpy 2.x；不需要 PyTorch
