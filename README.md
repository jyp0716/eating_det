# Eating Detection · Ego4D 421

基于 Ego4D 421 个视频的进食行为检测项目：SigLIP2 视觉塔提取 2 fps 特征，接因果 TCN 多 head 集成、MA9 平滑与滞回解码，输出 `EATING` / `QUIET` 状态。当前同时支持：

- 浏览器实时摄像头 demo（端侧 + 云端 Qwen 状态对比，可选手部坐标）
- RK3588 板端 RKNN 推理（base-384 e120，视觉塔单帧约 377 ms）
- base-384 与 so400m 两个编码器的离线训练、评测与导出脚本

## 结果速览

数据：421 个视频（train 295 / val 63 / test 63），2 fps 共 1,222,637 帧；test 集 63 个视频、236 个合并 GT 事件。

| 模型 | default 帧 AP | sensitive 帧 AP | default AUC | default 召回 / 误报 / p90 | sensitive 召回 / 误报 / p90 |
|---|---:|---:|---:|---|---|
| so400m e60（400M） | 0.3634 | 0.3947 | 0.8965 | 0.564 / 3.42/h / 5.50s | 0.703 / 8.43/h / 4.60s |
| base e60 | 0.3152 | 0.3622 | 0.8772 | 0.517 / 2.49/h / 6.58s | 0.686 / 9.06/h / 6.53s |
| base e100 | 0.3014 | 0.3587 | 0.8791 | 0.394 / 1.48/h / 14.76s | 0.614 / 6.53/h / 5.35s |
| **base e120** | **0.3392** | **0.3738** | **0.8813** | 0.470 / 2.28/h / 5.45s | 0.619 / 7.12/h / 4.85s |

- base 视觉塔 93.18M 参数，so400m 视觉塔 428.23M 参数，base 小约 4.6 倍。
- base e120 是三组 base 实验里综合最好的：帧 AP 约为 400M 的 93%，AUC 约 98%，事件召回和覆盖率仍低于 400M。
- base e120 的均衡工作点 0.75/0.375 召回 0.542、误报 3.75/h、p90 4.81s；现场虚警偏高，阈值改为更保守的 **0.90/0.65**；平滑只保留 MA9 和 EMA，EMA alpha 可在 0.10 到 0.50 调节，默认 0.30。sensitive 工作点 0.65/0.325 召回 0.674、误报 9.36/h。
- RK3588 上 base-384 FP16 RKNN 188 MB，视觉塔中位 377 ms/帧（约 2.6 fps），峰值内存 382 MB；400M 模型 851 MB，约 1.61 s/帧（约 0.6 fps）。

完整记录见 [base 60/100/120 对比](docs/EXPERIMENTS_BASE.md) 和 [400M e60 实验记录](docs/EXPERIMENTS_400M.md)。

## 仓库结构

```text
webdemo/                 浏览器实时 demo（HTML/CSS/JS）与本地 Python 服务
  hands/                 MediaPipe Hands 本地资源，离线运行，不依赖 CDN
scripts/                 训练、评测、导出、板端推理与 RKNN 导出脚本
docs/                    demo、RK3588 部署与实验文档
experiments/             小型评测结果、阈值 sweep、板端报告
training/                训练流程与 base 适配说明
models/                  权重放置约定与来源（权重本身不提交）
third_party/             第三方资源说明
demo/                    可选的本机 OpenCV 摄像头 demo
```

## 快速开始

### 1. 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

浏览器 demo 需要 `torch`、`transformers`、`opencv-python`、`numpy`；板端运行时只用 `numpy`、`Pillow` 和 `librknnrt.so`，不需要 PyTorch。训练建议使用 CUDA GPU，评测也可在 Apple Silicon MPS 或 CPU 上跑。

### 2. 模型文件

仓库不包含大文件，按 [models/README.md](models/README.md) 准备：

- `models/siglip2_base_384/`：`google/siglip2-base-patch16-384` 权重
- `models/siglip2_so400m_384/`：`google/siglip2-so400m-patch14-384` 权重
- `models/siglip2_tcn_base384_e120/`：base e120 / 421 的 13 个 `head_*.pt`
- `models/siglip2_tcn_421/`：so400m e60 / 421 的 13 个 `head_*.pt`
- 板端 `vision_base_384.rknn` 与 `tcn_heads_base_e120.npz` 按 [docs/RK3588_DEPLOY.md](docs/RK3588_DEPLOY.md) 导出

### 3. 启动浏览器 demo

RK3588 板端已启动 `board_server.py` 时，Mac 或 Linux 主机把 8770 转到本机：

```bash
python webdemo/server.py --port 8766 --edge-url http://127.0.0.1:8770
```

打开 <http://127.0.0.1:8766/>，点右上角“开启摄像头”。页面默认使用 base 配置：`default` profile、EMA alpha 0.30、high 0.90 / low 0.65。平滑方式可以在 MA9 和 EMA 之间切换，EMA 的 alpha 用滑杆在 0.10 到 0.50 调节。

如果本机已有 base 权重，也可以不接板子，直接用本机 MPS / CPU：

```bash
python webdemo/server.py --port 8766 \
  --model-dir models/siglip2_tcn_base384_e120 \
  --encoder models/siglip2_base_384
```

不传 `--model-dir` 和 `--encoder` 时，本地回退默认读取 400M 模型：

```bash
python webdemo/server.py --port 8766 \
  --model-dir models/siglip2_tcn_421 \
  --encoder models/siglip2_so400m_384
```

云端 Qwen 对比是可选功能，默认使用 `QWEN_TOKEN_PLAN_CN_API_KEY` 环境变量（也兼容本机凭据文件），API key 不会下发到浏览器；在页面关闭“云端对比”开关即可只跑端侧。相关模型名和地址可用 `QWEN_MODEL`、`QWEN_BASE_URL` 覆盖。

手部位置在浏览器端由 MediaPipe Hands 检测，约 10 Hz，叠加在摄像头画面中，并在状态栏显示归一化 `X, Y`。坐标相对整个摄像头画面，左上角 (0,0)，右下角 (1,1)，不镜像；完整数据和云台接入方式见 [docs/DEMO.md](docs/DEMO.md#手部坐标)。

### 5. 把体验链接/代理发给朋友

如果朋友能 SSH 到 RK3588 板子，推荐让他在自己电脑上跑一个纯标准库的轻量代理。不需要装 PyTorch、不需要模型文件，也不需要你的 Mac 一直开着：

```bash
git clone https://github.com/jyp0716/eating_det.git
cd eating_det

# 终端 1：把板端 8770 转到本机（地址、端口和密码用你现有的板子连接方式）
ssh -N -L 8770:127.0.0.1:8770 -p <ssh-port> <user>@<board-host>

# 终端 2：起页面和端侧代理
python3 webdemo/edge_proxy.py --port 8766 --edge-url http://127.0.0.1:8770
```

打开 <http://127.0.0.1:8766/>。浏览器在 localhost 下可以正常申请摄像头权限；端侧推理走 RK3588，手部检测在浏览器本地运行。轻量代理不包含云端 Qwen 对比，页面会自动关闭“云端对比”开关。

如果不想让朋友装任何东西，可以在你的 Mac 上把当前 Web 服务通过 HTTPS 隧道暴露出去（例如 Cloudflare quick tunnel / ngrok），再把公网地址给他；这样需要你的 Mac 保持运行，云端对比也可用。公开链接不要长期保留，演示结束后及时关掉。

### 6. RK3588 板端

```bash
cd /opt/rk_eating
PYTHONPATH=/opt/rk_eating/pylibs:/opt/rk_eating/scripts \
  python3 -u scripts/board_server.py \
    --model /opt/rk_eating/models/vision_base_384.rknn \
    --tcn /opt/rk_eating/fixtures_base/tcn_heads.npz \
    --port 8770
```

完整的模型导出、文件布局、SSH 端口转发、板端校验和速度记录见 [docs/RK3588_DEPLOY.md](docs/RK3588_DEPLOY.md)。

## 评测与训练

- base 适配与 60/100/120 epoch 训练、阈值 sweep：[training/README.md](training/README.md)
- base 结果：[docs/EXPERIMENTS_BASE.md](docs/EXPERIMENTS_BASE.md)
- 400M 结果：[docs/EXPERIMENTS_400M.md](docs/EXPERIMENTS_400M.md)
- 平滑方式对比：[docs/SMOOTHING_421.md](docs/SMOOTHING_421.md)

评测脚本：

```bash
python scripts/eval_ensemble.py --work <work-dir> --eval-split test --out eval_ap_test.json
python scripts/sweep_thresholds.py --work <work-dir> --eval-split test --profile default --out sweep_test_default.json
```

## 当前限制

- 训练数据是 Ego4D 第一人称视频，浏览器 demo 的摄像头是第三人称近景，拿杯子、餐具、食物容器等物体可能触发误报，属于域偏移。
- base e120 的帧 AP 和 AUC 已接近 400M，事件召回与覆盖率仍有差距；目前更适合作为轻量模型和端侧 demo，不建议直接替代 400M 做精度优先的离线任务。
- 板端实测基于 FP16 RKNN，FP16 特征相对 PyTorch fp32 有轻微漂移；阈值和触发点应以现场为准。
- 页面显示层对端侧和云端状态都做了 2 次确认和 1.2 秒最短保持，状态切换会比原始分数滞后约 2 到 3 秒，用来避免 `EATING` / `QUIET` 闪烁。

## 第三方资源

`webdemo/hands/` 来自 `@mediapipe/hands` 0.4.1675469240（Apache-2.0），说明见 [webdemo/hands/NOTICE.md](webdemo/hands/NOTICE.md)。Ego4D 数据与 SigLIP2 权重遵循各自原始许可，本仓库不附带数据与权重。
