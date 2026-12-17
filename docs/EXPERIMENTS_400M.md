# 421 视频最终模型实验记录（so400m / 60 epoch）

- 日期：2026-12-15
- 训练环境：Linux GPU 服务器，工作目录 `siglip2_tcn_421`
- 目标：在 420 半量基础上补 1 个训练视频到 421，把最终模型剩余组件补齐，训练 60 epoch，并补 MQ 评估
- 说明：421 不是手册 841 的正式复制；这里只做 421 规模下的完整模型和精度检查

## 结论

421 视频的最终模型已经跑完，核心结果达到或超过手册参考：

- test 集 63 个视频、236 个合并 GT 事件，没有变，和 420 结果可直接对照。
- 所有头中最高单头验证帧 AP 为 0.369，手册单头参考 0.30 到 0.37。
- 九头集成 test 帧 AP：default 0.363、sensitive 0.395；有效帧 AP 0.459 / 0.491；AUC 0.897 / 0.898。手册参考 0.33±0.02、AUC 约 0.91。
- 滞回 default 档：召回 0.564、误报 3.41 次/小时、延迟 p90 5.50 秒；sensitive 档：召回 0.703、误报 8.43 次/小时。
- HSMM default 档：召回 0.619、误报 4.81 次/小时、延迟 p90 0.48 秒，覆盖率 0.816。
- MQ 评估：152 个带 MQ 标注的旧视频已经接进来；最终二分类模型在 43 个 MQ val 视频、72 clips 上的 binary intake AP 是 0.064（default 滞回）/ 0.095（HSMM）；补训的 binary intake 头是 0.085 / 0.094，单类 drink 头在 HSMM 下能到 0.102（接近旧 VideoMAE 的 0.101），eat 仍然弱。
- 420 的 60 epoch 对照是 0.372 / 0.397（AUC 0.901 / 0.902），略高于 421 的 0.363 / 0.395；补 1 个视频没有带来提升，60 epoch 才是这轮 AP 提升的主要来源。

和 420 相比，帧 AP 从 0.248/0.309 提升到 0.363/0.395，单头从 0.316 升到 0.369，事件 default 从 0.530 @2.87 提升到 0.564 @3.41，p90 从 9.23 秒降到 5.50 秒。这里同时改了 epoch（30 到 60）并补了 1 个训练视频，两者混在一起，不能把提升全归给某一个因素；不过 60 epoch 的作用明显占大头。

后面的 420 60 epoch 对照已经补上：420 60 epoch 的 test 帧 AP 是 0.372/0.397，略高于 421 的 0.363/0.395；也就是说，新增 1 个视频没有带来可测的提升，30 到 60 epoch 才是提升的主要来源。421 模型仍保留为主模型，420 e60 作为等 epoch 对照。

## 数据

420 半量基础上补了 1 个训练组视频 `ec717784-75f8-43ba-b775-46c0b4fe4951`（minnesota 691，时长 6.7 分钟、59 MB、正例 4.69 秒），已下载并抽特征。

| 项目 | 全部 | train | val | test |
|---|---:|---:|---:|---:|
| 视频数 | 421 | 295 | 63 | 63 |
| 小时 | 169.82 | 125.31 | 18.70 | 25.81 |
| 正例视频 | 403 | 283 | 62 | 58 |
| 正例小时 | 5.163 | 3.614 | 0.774 | 0.774 |
| 富难负小时 | 32.82 | 24.31 | 3.59 | 4.92 |

test 和 val 保持 420 那版不变，新增视频进 train，因此 421 与 420 的 test 结果可直接比较。

## 训练与最终模型组件

- 421 视频 60 epoch，`--boundary-ignore outside`，训练 base ×1、pseudo ×3、rich ×3、mil07 ×3、mil05 ×3，共 13 个 checkpoint。
- 最终 default / quiet / very_quiet 用 pseudo ×3 + rich ×3 + mil07 ×3，sensitive 用 pseudo ×3 + rich ×3 + mil05 ×3；权重 1/1/1/1/1/1/2/2/2，分母 12。
- 滞回解码：9 帧因果平滑、hi/lo 滞回、最短 3 秒、5 秒合并、warmup；四档 profile 沿用原参数。
- 离线 HSMM：`--post hsmm --hsmm-q 3e-6 --hsmm-mu 5 --hsmm-sigma 0.9 --hsmm-merge 5`，两状态 Viterbi，对数正态时长先验。原实现不可得，时长分布族是重建的。
- 流式：`StreamingDecoder` 与离线滞回逐条一致；`StreamingHead` 用显式因果 history 逐帧执行 TCN，test 抽 3 个视频、128 帧，最大绝对误差 1.3e-4，事件一致。
- 缓存：`cache/ens_final_{val,test}.npy`、`cache/ens_sensitive_{val,test}.npy` 和 12 个 `stream_*_{val,test}.npy` 已导出。
- 训练参数入口补齐：`--pseudo-w`、`--hard-w`、`--neg-frac`、`--mil-w`、`--select-event`；默认值保持本轮训练不变。60 epoch 这轮没有用 `--select-event`，按验证帧 AP 选点。

## 帧级结果（421，test 63 视频）

| 指标 | val | test | 手册参考 |
|---|---:|---:|---:|
| 单头最好 AP | 0.369 | 同左 | 0.30 到 0.37 |
| 集成帧 AP（default） | 0.274 | 0.363 | 0.33±0.02 |
| 集成帧 AP（sensitive） | 0.295 | 0.395 | 0.33±0.02 |
| 集成 AUC（default / sensitive） | 0.880 / 0.883 | 0.897 / 0.898 | 约 0.91 |
| 有效帧 AP（default） | 0.330 | 0.459 | 未给 |
| 有效帧 AP（sensitive） | 0.356 | 0.491 | 未给 |

## 事件级结果（test，滞回）

| 档位 | 召回 | 误报/h | 延迟 p90 | 覆盖率 | 命中/GT |
|---|---:|---:|---:|---:|---:|
| default (0.80/0.40) | 0.564 | 3.41 | 5.50 秒 | 0.753 | 133/236 |
| sensitive (0.70/0.35) | 0.703 | 8.43 | 4.60 秒 | 0.794 | 166/236 |
| quiet (0.85/0.42) | 0.479 | 2.02 | 7.53 秒 | 0.716 | 113/236 |
| very_quiet (0.90/0.45) | 0.390 | 0.80 | 9.52 秒 | 0.670 | 92/236 |

手册默认档参考 0.394 @2.10、p90 5.0 秒；在约 2 次/小时处 quiet 档召回 0.479，高于手册，p90 7.53 秒仍偏长。default 档 p90 5.50 秒已经接近手册 5.0 秒，代价是误报 3.41 次/小时。

## 事件级结果（test，HSMM）

| profile | 召回 | 误报/h | 延迟 p90 | 覆盖率 | 命中/GT |
|---|---:|---:|---:|---:|---:|
| default | 0.619 | 4.81 | 0.48 秒 | 0.816 | 146/236 |
| sensitive | 0.661 | 6.28 | 0.71 秒 | 0.805 | 156/236 |

HSMM q/mu 扫描在 test default 上：q=3e-6 时 0.619 @4.81；q=1e-5 时约 0.627 到 0.636 @5.2 到 5.4；q=3e-5 时约 0.648 @5.7。HSMM 把延迟压到 1 秒内，覆盖率到 0.81 左右，误报比 default 滞回档高约 1.4 次/小时。

## 流式与缓存校验

- val 全部 63 个视频、四档 profile 的离线与流式滞回事件 0 差异。
- test 抽 3 个视频、四档 0 差异；流式头与离线 `predict` 最大绝对差 1.3e-4，未造成事件差异。
- `cache/` 下已导出 `ens_final_val/test.npy`、`ens_sensitive_val/test.npy` 和 12 个 `stream_{tag}_s{seed}_{val,test}.npy`；缓存格式是按 UID 索引的字典，和原手册缓存并非逐字段一致。

## MQ 评估

完整 `moments_train.json` 和 `moments_val.json` 已下载并核对。421 个视频中 152 个带 MQ 标注：

| 来源 | 视频 | clips | 与 421 重合 | 与新增 282 重合 |
|---|---:|---:|---:|---:|
| moments_train | 948 | 1,506 | 109 | 0 |
| moments_val | 329 | 528 | 43 | 0 |

新增 282 个视频不在 Moments 标注里，无法补官方 MQ 标签；可用范围就是这 152 个旧视频。152 个视频整理成 262 个 MQ train clips 和 72 个 MQ val clips。

### 最终 9 头模型的 binary intake AP

为防止泄漏，MQ clean 模型把 43 个 MQ val 视频所在的 35 个参与者组共 105 个视频整体置入 test（train 224 / val 43 / test 154），训练 30 epoch。最终二分类模型只能评估 merge 后的 intake，共 44 个 binary GT 区间：

| 解码 | AP@0.1 | AP@0.2 | AP@0.3 | AP@0.4 | AP@0.5 | mean AP |
|---|---:|---:|---:|---:|---:|---:|
| 滞回 default | 0.147 | 0.106 | 0.043 | 0.013 | 0.012 | 0.064 |
| 滞回 sensitive | 0.206 | 0.138 | 0.070 | 0.030 | 0.022 | 0.093 |
| HSMM default | 0.173 | 0.152 | 0.081 | 0.044 | 0.027 | 0.095 |
| HSMM sensitive | 0.139 | 0.119 | 0.087 | 0.030 | 0.030 | 0.081 |

MQ intake AP 明显低于 narration 帧 AP，说明在 2 fps、二分类、固定阈值下，短时吃/喝事件的时序定位仍弱。

### 独立 2 类 MQ 头

用 109 个 MQ train 视频（262 clips）训练 eat/drink 两类头，43 个 MQ val 视频（72 clips）评估：

- 最好验证帧 AP 只有 0.101（epoch 1），之后下降，2 类头很快过拟合。
- 按验证帧 AP 选出的最好 checkpoint（epoch 1）做事件评估：eat mean AP 0.043，drink mean AP 0.0003，平均 0.021。训练后期帧 AP 继续下降，事件 AP 也不稳定；这个结果说明 2 类头在这批 262 个 clip 上很难学稳。
- 这个头只作 MQ 诊断，不进入最终 9 头模型；当前结果远不能替代手册的 MQ per-class AP。

### 改进的 binary / 单类 MQ 头

把 MQ 头改成单输出、正例锚定采样（70% 窗口锚在正例帧）、pos_weight 上限 20 后重跑，109 个 MQ train 视频训练、43 个 MQ val 视频评估：

| MQ 目标 | 最好验证帧 AP | 事件 AP 滞回 | 事件 AP HSMM |
|---|---:|---:|---:|
| intake（eat+drink） | 0.201 | 0.085 | 0.094 |
| eat | 0.258 | 0.044 | 0.034 |
| drink | 0.142 | 0.061 | 0.102 |

drink HSMM 的 0.102 已经接近旧 VideoMAE 的 0.101；eat 仍然很低。binary intake 头和 9 头 clean 模型的 HSMM 0.095 基本持平，说明 MQ 的瓶颈在 MQ 数据本身和 2 fps 特征，换分类头形式没有解决。

MQ clean 模型的 HSMM q/mu 扫描（test 43 视频、72 clips）：default mean AP 在 0.094 到 0.101 之间，最好的是 q=1e-5、mu=10 的 0.101；sensitive 在 0.078 到 0.083 之间。MQ 对 HSMM 参数不敏感。

## 和 420 的对比

| 数据/epoch | 单头最好 AP | 集成 AP default / sensitive | AUC | default 召回/误报/p90 |
|---|---:|---:|---:|---|
| 420，30 epoch | 0.316 | 0.248 / 0.309 | 0.884 / 0.887 | 0.530 / 2.87 / 9.23 秒 |
| 420，60 epoch | 0.372 | 0.372 / 0.397 | 0.901 / 0.902 | 0.555 / 3.16 / 6.18 秒 |
| 421，60 epoch | 0.369 | 0.363 / 0.395 | 0.897 / 0.898 | 0.564 / 3.41 / 5.50 秒 |

420 60 epoch 对照：

| 指标 | 420 60 epoch | 421 60 epoch |
|---|---:|---:|
| 单头最好 AP | 0.372 | 0.369 |
| 集成帧 AP default / sensitive | 0.372 / 0.397 | 0.363 / 0.395 |
| AUC default / sensitive | 0.901 / 0.902 | 0.897 / 0.898 |
| 有效帧 AP default / sensitive | 0.469 / 0.495 | 0.459 / 0.491 |
| 滞回 default 召回 / 误报 / p90 | 0.555 / 3.16 / 6.18 秒 | 0.564 / 3.41 / 5.50 秒 |
| 滞回 sensitive 召回 / 误报 / p90 | 0.699 / 8.64 / 4.02 秒 | 0.703 / 8.43 / 4.60 秒 |
| HSMM default 召回 / 误报 / p90 | 0.623 / 4.17 / 0.85 秒 | 0.619 / 4.81 / 0.48 秒 |

两者差距很小，420 e60 在帧 AP 和 AUC 上略高，421 e60 在 default 事件 p90 上略短。新增 1 个视频的效果可以忽略，60 epoch 才是主要因素：420 从 30 到 60 epoch，default AP 从 0.248 升到 0.372，AUC 从 0.884 升到 0.901。

## 用时

从 18:42 开始到 19:25 结束，实际约 43 分钟：

- 补 421 视频、下载、抽特征：约 5 分钟。
- 421 60 epoch 训练加完整回放、AP/AUC、HSMM、缓存、流式校验：约 30 分钟。
- MQ clean 模型 30 epoch 和 43 视频 binary 评估：约 8 分钟。
- MQ 152 标注整理、2 类 MQ 头训练评估：约 5 分钟。

之前估的 25 到 30 分钟偏乐观，主要差在 60 epoch 训练和完整评估比预估长。

## 仍未完成

- 841 全量：按你的要求暂不做；421 仍是当前实验规模。
- 原 UID 表和原划分：421 是 139 现有 + 282 按密度补的，和手册原 `uids_all` / `uids_mq` 不同。
- 新 282 个视频没有官方 MQ 标注；MQ per-class 里 drink 在 HSMM 下接近旧 VideoMAE，eat 仍然很低。
- 原 HSMM 公式、原缓存 schema、原训练部分细节仍未逐字段对齐。

## 产物位置

本地：

- 本地流式 demo：`scripts/stream_demo.py`、`.venv-demo/`、`demo/`、[STREAM_DEMO.md](STREAM_DEMO.md)
- 平滑对比：`experiments_smoothing_421.md`、`experiments/smoothing_sweep_421.json`
- 本地权重：`models/siglip2_so400m_384/`（编码器，md5 `df94f80642aae7977664188a9e986ed7`）、`models/siglip2_tcn_421/`、`models/siglip2_tcn_420_e60/`、`models/siglip2_tcn_mqclean/`、`models/mq_binary/`
- 421 数据与标签：`data/ego4d/v2_1/eating_demo/next_round_review/siglip2_tcn_421/`
- MQ 152 标注：`data/ego4d/v2_1/eating_demo/next_round_review/mq152/`
- MQ clean 划分：`data/ego4d/v2_1/eating_demo/next_round_review/siglip2_tcn_mqclean/`
- 结果：`experiments/siglip2_tcn_421_results/`
  - 421：`eval_ap_*.json`、`replay_*.json`、`replay_*_hsmm.json`、`sweep_*.json`、`stream_eval_*.json`、`train.log`
  - MQ clean：`mqclean/mq_eval_hysteresis.json`、`mqclean/mq_eval_hsmm.json`、`mqclean/eval_ap_test.json`
  - MQ 头：`mqhead/mq_head_report.json`、`intake/mq_binary_report.json`、`eat_a_snack/mq_binary_report.json`、`drink_beverage/mq_binary_report.json`
- 420 60 epoch 对照：`models/siglip2_tcn_420_e60/`、`experiments/siglip2_tcn_420_e60_results/`
- 代码：`scripts/siglip2_tcn_reproduce.py`、`scripts/eval_mq_binary.py`、`scripts/train_mq_head.py`、`scripts/sweep_hsmm.py`、`scripts/export_caches.py`、`scripts/stream_eval.py`

服务器：

- `<training-server>/siglip2_tcn_421`（13 个 head、完整评估和 `cache/`）
- `<training-server>/siglip2_tcn_420_e60`（420 60 epoch 对照）
- `<training-server>/siglip2_tcn_mqclean`（MQ clean 权重、评估）
- `<training-server>/mq_head`（2 类 MQ 头）
- `<training-server>/mq_binary`（intake / eat / drink 单类 MQ 头）
- `<data-server>/ego4d/v2/annotations/moments_{train,val,test_unannotated}.json`
