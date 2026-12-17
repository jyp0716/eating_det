# RK3588 导出与板端部署

目标硬件：ATK-DLRK3588（RK3588，8 核，约 7.7 GiB 内存，无 GPU）。视觉塔走 RKNN NPU，TCN 用 numpy 在 CPU 运行，板端通过 HTTP 8770 对外提供推理服务。

板端目录约定：

```text
/opt/rk_eating/
  librknnrt.so              RKNN Runtime 2.5.0
  pylibs/                   Python 依赖（numpy、Pillow 等）
  models/                   RKNN 模型
  fixtures_base/            base-384 夹具与 tcn_heads.npz
  fixtures/                 400M 夹具与 tcn_heads.npz
  scripts/                  board_server.py、board_rknn_eval.py、tcn_numpy.py、rknn_ctypes.py
  logs/                     板端日志
  reports/                  板端评测报告
```

`rknn_ctypes.py` 用 ctypes 直接加载 `librknnrt.so`；板端系统自带的 librknnrt 版本如果低于 2.5.0，需要把 2.5.0 的 `librknnrt.so` 一起放到 `/opt/rk_eating/librknnrt.so`。

## 当前部署：base-384 e120

### 模型与速度

| 项目 | 结果 |
|---|---:|
| 视觉塔 | SigLIP2-base-patch16-384，93.18M 参数，12 层，hidden 768 |
| TCN | base e120 / 421，13 个 head，输入 768 维 |
| ONNX | 356 MB，输入 `pixel_values [1,3,384,384]`，输出 `[1,768]` |
| RKNN FP16 | 188 MB（sha256 `1db11c0aa467...`），build 19.76 s，optimization_level=3，无量化 |
| 板端 init | 0.35 s |
| 视觉塔延迟 | 中位 377 ms/帧（min 362，max 551），约 2.6 fps |
| TCN 延迟 | 16.2 ms/帧 |
| 峰值 RSS | 382 MB |
| 11 帧夹具特征 | cosine 0.99977，NRMSE 0.0215，max_abs 0.034 |

板端报告：[experiments/rk_base_export/board_eval_base.json](../experiments/rk_base_export/board_eval_base.json)；转换报告：[vision_base_384.convert.json](../experiments/rk_base_export/vision_base_384.convert.json)。

板端启动：

```bash
cd /opt/rk_eating
PYTHONPATH=/opt/rk_eating/pylibs:/opt/rk_eating/scripts \
  nohup python3 -u scripts/board_server.py \
    --library /opt/rk_eating/librknnrt.so \
    --model /opt/rk_eating/models/vision_base_384.rknn \
    --tcn /opt/rk_eating/fixtures_base/tcn_heads.npz \
    --port 8770 > logs/board_server_base.log 2>&1 &
```

健康检查：

```bash
curl http://127.0.0.1:8770/api/health
# {"ok": true, "backend": "rk3588", "device": "rk3588", "encoder_loaded": true, ...}
```

### 从浏览器 demo 接入

板端在远端时，先把 8770 转发到本机，再让 Web 服务指向转发口：

```bash
# 终端 A：SSH 端口转发（端口和地址替换为实际环境）
ssh -N -L 8770:127.0.0.1:8770 -p <ssh-port> <user>@<board-host>

# 终端 B：Web 服务
python webdemo/server.py --port 8766 --edge-url http://127.0.0.1:8770
```

浏览器仍访问 <http://127.0.0.1:8766/>，端侧推理在板子上完成。通过带宽较低的隧道访问时，实测单次 HTTP 往返约 1.1 秒，其中板端 `infer_ms` 约 0.50 到 0.53 秒；同局域网直连会更接近板端 377 ms。

### 板端参数

base e120 当前默认 `default` profile、`high=0.90`、`low=0.70`，平滑为 EMA alpha 0.20；Web 页面默认即此配置，可切 MA9 或在 0.10 到 0.50 调节 alpha。阈值来源见 [EXPERIMENTS_BASE.md](EXPERIMENTS_BASE.md)。如有旧 400M 模型，它仍保留在板端时，可把 `--model` 和 `--tcn` 换回：

```bash
--model /opt/rk_eating/models/vision_siglip2_so400m_384.rknn \
--tcn   /opt/rk_eating/fixtures/tcn_heads.npz
```

## 400M 旧模型记录

| 项目 | 结果 |
|---|---:|
| 视觉塔 | SigLIP2-so400m-patch14-384，428.23M 参数，27 层，hidden 1152 |
| ONNX | 1.71 GB；输入 `[1,3,384,384]`，输出 `[1,1152]` |
| RKNN FP16 | 851 MiB（891,947,456 bytes），build 40.55 s |
| 板端 init | 1.43 s |
| 视觉塔延迟 | 中位 1612 ms/帧（min 1567，max 1682），约 0.6 fps |
| TCN 延迟 | 16.75 ms/帧 |
| 峰值 RSS | 1054 MiB |
| 11 帧夹具特征 | cosine 0.99949，NRMSE 0.0320 |
| 42 帧示例序列特征 | cosine 0.99941，NRMSE 0.0343 |
| 端到端 | 约 1.66 s/帧 |

板端报告：[experiments/rk400m_export/board_eval.json](../experiments/rk400m_export/board_eval.json)。400M default 档示例事件起点相对 PyTorch 参考晚 0.5 秒，TCN 分数最大偏移约 0.044；FP16 有轻微数值漂移，不能视为逐位一致。

## 从权重到 RKNN 的复现步骤

以下操作在安装 RKNN-Toolkit2 2.5.0 的 Linux 环境完成，脚本在 `scripts/`：

```bash
# 1. 视觉塔 ONNX；--frame 只用于 trace 的示例视频
python scripts/export_vision_onnx.py \
  --encoder models/siglip2_base_384 \
  --out artifacts/vision_base_384.onnx \
  --frame <sample-video.mp4>

# 2. TCN 头 -> numpy 权重
python scripts/export_tcn_numpy.py \
  --model-dir models/siglip2_tcn_base384_e120 \
  --out artifacts/tcn_heads_base_e120.npz

# 3. ONNX -> RKNN FP16（无量化）
python scripts/convert_rknn.py \
  --onnx artifacts/vision_base_384.onnx \
  --out artifacts/vision_base_384.rknn \
  --opt 3

# 4. 生成夹具并在板端评估（可选）
PYTHONPATH=/opt/rk_eating/pylibs:/opt/rk_eating/scripts python3 scripts/board_rknn_eval.py \
  --library /opt/rk_eating/librknnrt.so \
  --model /opt/rk_eating/models/vision_base_384.rknn \
  --fixtures /opt/rk_eating/fixtures_base \
  --report /opt/rk_eating/reports/board_eval_base.json --runs 5
```

夹具需要包含：`vision_fixtures_pixels.npy`、`vision_fixtures_ref.npy`、`sample_pixels.npy`、`sample_ref_features.npy`、`sample_ref_scores.npy`、`tcn_heads.npz`。`vision_fixtures_ref` 是用 PyTorch 视觉塔在对应像素上算出的 fp32 参考特征；`sample_ref_scores` 是用 numpy TCN 参考分数。仓库不附带这些二进制文件，也不附带 RKNN 模型和 TCN 权重。

`export_vision_onnx.py` 输出的是 `vision_model` 的 `pooler_output`（MultiheadAttentionPoolingHead），和训练特征一致；输入归一化是除以 255 后按 mean=std=0.5 做标准化（`preprocessor_config.json`）。

## 开机自启

板端服务已经用 systemd 托管，板子重启后会自动拉起 `board_server.py`。仓库里的 unit 模板是 `scripts/eating-edge.service`：

```bash
sudo cp scripts/eating-edge.service /etc/systemd/system/eating-edge.service
sudo systemctl daemon-reload
sudo systemctl enable --now eating-edge
sudo systemctl status eating-edge
```

查看状态和日志：

```bash
systemctl is-active eating-edge
journalctl -u eating-edge -n 50 --no-pager
# board_server 的 stdout 同时追加到 logs/board_server_base.log
```

如果手工改过 `--model` / `--tcn`，要同步修改 unit 的 `ExecStart` 后执行 `systemctl daemon-reload && systemctl restart eating-edge`。本地到板子的 SSH 端口转发仍需在 Mac 侧保持，可以用一个循环自动重连。

## 已知限制

- RK3588 只有 CPU 和 NPU，视觉塔是瓶颈；base-384 FP16 约 2.6 fps（裸模型）或 0.9 到 2 fps（经网络与 Web 管线），还达不到稳定 2 fps 的实时性时，需要继续优化预处理、输入尺寸或尝试量化。
- FP16 特征相对 PyTorch fp32 有轻微漂移，base 的 11 帧夹具 cosine 0.99977、NRMSE 0.0215；阈值附近的触发点可能移动。
- 板端 TCN 和 Python 的服务状态是内存中的会话；重启进程会清空会话状态。
- 为了便于远程演示，SSH 隧道或端口转发只应绑定本机回环地址，不要把 8770 直接暴露到公网。
