# Web 实时 Demo

浏览器摄像头 demo 位于 `webdemo/`，启动后访问 <http://127.0.0.1:8766/>。页面只保留实时摄像头模式，展示当前状态、分数与触发曲线、端云状态对比、触发事件和手部坐标。

## 架构

```text
浏览器摄像头 2 fps 抓帧
        │
        ├── /api/frame ──► 本地 Mac MPS / CPU 模型，或 --edge-url 转发到 RK3588
        ├── /api/cloud ──► 云端 Qwen（3 秒滑动窗口，可选）
        └── MediaPipe Hands（浏览器端，约 10 Hz）
```

- 端侧推理由浏览器逐帧调用 `/api/frame`；端侧模型返回分数、`active` 和事件。
- 云端每 1.5 秒提交一个 3 秒窗口（最多 6 帧，50% 交叠），结果约 2 秒返回。
- 端云对比卡片只显示端侧/云端状态 `EATING` / `QUIET` 以及 `一致` / `分歧`。两个状态只在云端窗口结果回来时成对更新。
- 端侧显示和云端显示都做 2 次确认和 1.2 秒最短保持；云端在前面还保留近 2 窗平滑。状态切换不会因为单帧抖动而闪烁。
- 时序图显示最近 30 秒，顶部琥珀色横条为云端触发，红色区间为端侧触发，蓝色折线为分数。下方滚动条可以回看历史；关闭“云端对比”后只显示端侧。

## 启动

### 端侧使用 RK3588 板端

板端先启动 `board_server.py`（见 [RK3588_DEPLOY.md](RK3588_DEPLOY.md)），然后把板端 8770 端口转到本机：

```bash
ssh -N -L 8770:127.0.0.1:8770 -p <ssh-port> <user>@<board-host>
```

另一个终端启动 Web 服务：

```bash
python webdemo/server.py --port 8766 --edge-url http://127.0.0.1:8770
```

页面健康状态会显示 `RK3588 · 就绪`。如果板端在局域网内可直接访问，也可以直接写 `--edge-url http://<board-ip>:8770`。

### 端侧使用本机 MPS 或 CPU

```bash
# base-384 e120
python webdemo/server.py --port 8766 \
  --model-dir models/siglip2_tcn_base384_e120 \
  --encoder models/siglip2_base_384

# 400M（默认本地回退）
python webdemo/server.py --port 8766 \
  --model-dir models/siglip2_tcn_421 \
  --encoder models/siglip2_so400m_384
```

不传 `--model-dir` 和 `--encoder` 时使用 400M 路径。`--edge-url` 优先于本地模型；设置该参数后不会在本机加载视觉塔。

### 云端 Qwen

- API key 从环境变量 `QWEN_TOKEN_PLAN_CN_API_KEY` 读取，也兼容本机 `~/.dsh/.credentials.yaml`（只在服务端使用，不下发到浏览器）。
- `QWEN_MODEL` 默认 `qwen3.8-max`；`QWEN_BASE_URL` 默认 `https://dashscope.aliyuncs.com/compatible-mode/v1`。
- 页面右上角“云端对比”开关可以随时关闭；关闭后不发起云端请求。

## 端侧配置

页面预设：

| 预设 | profile | 平滑 | high / low | 用途 |
|---|---|---|---:|---|
| **base 推荐（保守）** | default | **EMA 0.3** | **0.90 / 0.65** | 当前 base e120 默认，降低虚警并改善响应 |
| base 稳定 | default | MA9 | 0.90 / 0.65 | 之前的稳版，可切回对比 |
| 400M 旧端侧 | default | MA9 | 0.90 / 0.60 | 400M 模型原默认，base 不建议 |
| 均衡档 | default | MA9 | 0.75 / 0.375 | 召回/误报折中，虚警比默认档高 |
| 旧默认 | default | MA9 | 0.80 / 0.40 | 保守档 |
| quiet | quiet | MA9 | 0.85 / 0.42 | 更低误报 |
| very_quiet | very_quiet | MA9 | 0.90 / 0.45 | 误报最低 |
| sensitive | sensitive | MA9 | 0.70 / 0.35 | mil05 高召回 |
| ema | ema | EMA 0.2 | 0.70 / 0.40 | 低延迟对照 |

base e120 的 test 结果和档位建议见 [EXPERIMENTS_BASE.md](EXPERIMENTS_BASE.md)。当前页面默认值是 `base` 预设：`default` profile、EMA 0.3、0.90/0.65。这个档位高于原来的 0.75/0.375，优先降低虚警，代价是召回和覆盖率会下降；EMA 0.3 比 MA9 响应更快，`base_ma9` 预设保留了原来的 MA9 0.90/0.65。如果现场需要更多召回，再考虑 0.75/0.375 或 0.80/0.40。

参数（平滑方式、high、low、预设）变化后会重置当前摄像头会话再继续，避免旧分数和新参数混在一起。修改后需要点“应用配置”或触发 change。

## 给朋友体验

朋友能 SSH 到板子时，让他本机运行轻量代理即可，不需要 PyTorch 或模型文件：

```bash
git clone https://github.com/jyp0716/eating_det.git
cd eating_det

# 终端 1
ssh -N -L 8770:127.0.0.1:8770 -p <ssh-port> <user>@<board-host>

# 终端 2
python3 webdemo/edge_proxy.py --port 8766 --edge-url http://127.0.0.1:8770
```

打开 <http://127.0.0.1:8766/>。`edge_proxy.py` 只依赖 Python 标准库，负责静态页面、`/api/frame` 和 `/api/reset` 转发、手部状态 `/api/hand`；`/api/cloud` 返回 503，页面检测到 `cloud_configured=false` 后会自动关闭云端开关。浏览器在 localhost 下可以正常使用摄像头，手部检测在浏览器本地运行，不占板端资源。

注意：SSH 隧道只转发本机回环的 8770；不要把板端 8770 或 SSH 端口暴露到公网。板子连接地址、端口和密码由你单独发给朋友，不要写进仓库或公开链接。

## 手部坐标

检测在浏览器端运行 MediaPipe Hands，资源位于 `webdemo/hands/`，不依赖 CDN。每个摄像头画面最多检测 2 只手，主显示面积最大的那只；视频上画出骨架、bbox 和中心十字，状态栏只显示归一化的 `X, Y`。

坐标约定：

- 相对整个摄像头画面，左上角 `(0,0)`，右下角 `(1,1)`，不镜像。
- `X/Y` 是手 bbox 中心；完整状态还包含 `bbox`、`palm`（landmark 9）、`wrist`（landmark 0）、`pixel`（像素坐标）和每只手的 21 个 landmark。
- 检测约 10 Hz，只负责手位置，不判断是否进食；不受端侧模型帧率影响。

三个接入入口，方便后续云台控制：

```js
// 1. 当前状态
const hand = window.getHandState();
// { visible, count, x, y, bbox, pixel, palm, wrist, side, hands, ts }

// 2. 每次检测更新
window.addEventListener('handupdate', (event) => {
  const hand = event.detail;
  if (hand.visible) {
    const errorX = hand.x - 0.5; // >0 手偏右，<0 手偏左
    const errorY = hand.y - 0.5; // >0 手偏下，<0 手偏上
  }
});

// 3. 服务端最新状态，供云台程序轮询
// GET http://127.0.0.1:8766/api/hand
```

浏览器每次检测会 `POST /api/hand`，服务端保存最新一帧，`GET /api/hand` 返回 `{ok, hand}`；`hand: null` 表示还没有检测结果。页面状态栏的手部坐标在未检测到手或关闭检测时显示 `--`。

## 接口

- `GET /api/health`：服务健康状态、端侧后端类型、模型加载状态、云端配置情况
- `POST /api/frame`：端侧单帧推理，请求体包含 `session_id`、`profile`、`smoothing`、`high`、`low`、`image`（data URL）、`frame_time`
- `POST /api/cloud`：云端多帧窗口判定，请求体包含拼好的时序图 `image` 和窗口帧数 `window`
- `GET /api/cloud/log`：最近的云端调用记录
- `POST /api/hand` / `GET /api/hand`：手部坐标状态
- `POST /api/reset`：重置指定端侧会话

## 代码结构

- `webdemo/index.html`：页面结构与文案
- `webdemo/app.js`：摄像头采集、端侧请求、端云状态对比、平滑、手部检测、图表
- `webdemo/style.css`：单屏自适应布局
- `webdemo/server.py`：本地 HTTPServer、端侧代理/本机推理、云端 Qwen 调用、手部状态
- `webdemo/edge_proxy.py`：给朋友体验用的纯标准库轻量代理，只转发板端推理，无云端
- `webdemo/hands/`：MediaPipe Hands 运行时与模型
- `scripts/board_server.py`：RK3588 板端 HTTP 服务
- `scripts/tcn_numpy.py`：板端 numpy TCN

## 摄像头与数据差异

训练数据是 Ego4D 第一人称视频，浏览器摄像头通常是第三人称近景。拿杯子、餐具、食物容器等物体可能触发误报，属于域偏移；阈值和现场摆放需要一起调。base 模型比 400M 更轻，但事件级召回和覆盖率仍偏低，精度优先场景应继续使用 400M。

## 相关文档

- [RK3588 导出与板端记录](RK3588_DEPLOY.md)
- [base 60/100/120 epoch 实验](EXPERIMENTS_BASE.md)
- [400M e60 实验记录](EXPERIMENTS_400M.md)
- [平滑方式与阈值对比](SMOOTHING_421.md)
