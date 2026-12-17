const FPS = 2;
const LOOK = 4;
const LOOK_SEC = LOOK / FPS;

const PRESETS = {
  base: {label: 'EMA 0.3 0.90/0.65（base 推荐）', profile: 'default', smoothing: 'ema:0.3', high: 0.90, low: 0.65},
  base_ma9: {label: 'MA9 0.90/0.65（base 稳定）', profile: 'default', smoothing: 'ma:9', high: 0.90, low: 0.65},
  edge: {label: 'MA9 0.90/0.60（400M 旧端侧）', profile: 'default', smoothing: 'ma:9', high: 0.90, low: 0.60},
  default: {label: 'MA9 0.80/0.40（旧默认）', profile: 'default', smoothing: 'ma:9', high: 0.80, low: 0.40},
  quiet: {label: 'MA9 0.85/0.42', profile: 'quiet', smoothing: 'ma:9', high: 0.85, low: 0.42},
  very_quiet: {label: 'MA9 0.90/0.45', profile: 'very_quiet', smoothing: 'ma:9', high: 0.90, low: 0.45},
  sensitive: {label: 'MA9 0.70/0.35（mil05）', profile: 'sensitive', smoothing: 'ma:9', high: 0.70, low: 0.35},
  ema: {label: 'EMA0.2 0.70/0.40', profile: 'ema', smoothing: 'ema:0.2', high: 0.70, low: 0.40},
};

const state = {
  preset: 'base', profile: 'default', smoothing: 'ema:0.3', high: 0.90, low: 0.65,
  cloudEnabled: true, localActive: false, localScore: null, lastStartTarget: null,
};
let camVideo;
let camActive = false;
let camStream = null;
let camToken = 0;
let camSession = '';
let camEvents = [];
let camPoints = [];
let camStart = 0;
let cloudToken = 0;
let cloudPending = 0;
let cloudLatestShown = -1;
let cloudDropped = 0;
const CLOUD_MAX_INFLIGHT = 2;
const CLOUD_WINDOW_SECONDS = 3.0;
const CLOUD_WINDOW_STEP = 1.5;
const CHART_WINDOW = 30;
let chartFollow = true;
let chartViewStart = 0;
let handDetector = null;
let handReady = false;
let handBusy = false;
let handEnabled = true;
let handError = '';
let handState = null;
let handLastPost = 0;
let cloudBuffer = [];
let cloudWindowOrigin = null;
let cloudLastSend = -1;
let cloudResults = [];
let cloudLatestCardEnd = -1;
let localStable = null;
let cloudStable = null;

const $ = (id) => document.getElementById(id);

function setPill(kind, text) {
  const pill = $('statePill');
  pill.className = 'state ' + kind;
  pill.textContent = text;
}

function makeStable(initial = false, holdMs = 1200, confirm = 2) {
  return {
    state: Boolean(initial), since: performance.now(), candidate: null,
    count: 0, candidateSince: 0, holdMs, confirm,
  };
}

function updateStable(tracker, candidate, now = performance.now()) {
  candidate = Boolean(candidate);
  if (!tracker) return candidate;
  if (candidate === tracker.state) {
    tracker.candidate = null;
    tracker.count = 0;
    return tracker.state;
  }
  if (tracker.candidate !== candidate) {
    tracker.candidate = candidate;
    tracker.count = 0;
    tracker.candidateSince = now;
  }
  tracker.count += 1;
  if (now - tracker.since >= tracker.holdMs && (tracker.count >= tracker.confirm || now - tracker.candidateSince >= 1000)) {
    tracker.state = candidate;
    tracker.since = now;
    tracker.candidate = null;
    tracker.count = 0;
  }
  return tracker.state;
}

function setStateBadge(id, active) {
  const node = $(id);
  if (!node) return;
  node.className = 'state ' + (active ? 'alert' : 'quiet');
  node.textContent = active ? 'EATING' : 'QUIET';
}

function setCloudCompare(kind, text) {
  const node = $('cloudCompare');
  if (!node) return;
  node.className = 'compare-note' + (kind ? ' ' + kind : '');
  node.textContent = text;
}

function resetCloudUI(message) {
  cloudLatestShown = -1;
  cloudLatestCardEnd = -1;
  cloudDropped = 0;
  cloudBuffer = [];
  cloudWindowOrigin = null;
  cloudLastSend = -1;
  cloudResults = [];
  cloudStable = makeStable(false, 1200, 2);
  setStateBadge('cloudLocalState', localStable ? localStable.state : false);
  setStateBadge('cloudState', false);
  setCloudCompare('', message || (state.cloudEnabled ? '等待画面…' : '云端对比已关闭'));
}

function startCloud() {
  cloudToken += 1;
  cloudLatestShown = -1;
  cloudLatestCardEnd = -1;
  cloudDropped = 0;
  cloudBuffer = [];
  cloudWindowOrigin = null;
  cloudLastSend = -1;
  cloudResults = [];
  cloudStable = makeStable(false, 1200, 2);
  if (!camActive || !state.cloudEnabled) return;
  setStateBadge('cloudLocalState', localStable ? localStable.state : false);
  setStateBadge('cloudState', false);
  setCloudCompare('', '等待画面…');
}

function loadSheetImage(source) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('frame decode failed'));
    image.src = source;
  });
}

async function buildSheet(frames, start) {
  const cols = frames.length <= 2 ? frames.length : (frames.length <= 6 ? 3 : 4);
  const rows = Math.ceil(frames.length / cols);
  const tileW = 384;
  const tileH = 288;
  const canvas = document.createElement('canvas');
  canvas.width = cols * tileW;
  canvas.height = rows * tileH;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (let index = 0; index < frames.length; index += 1) {
    const image = await loadSheetImage(frames[index].image);
    const x = (index % cols) * tileW;
    const y = Math.floor(index / cols) * tileH;
    ctx.drawImage(image, x, y, tileW, tileH);
    const label = (frames[index].time - start).toFixed(1) + 's';
    ctx.font = 'bold 22px ui-monospace, Menlo, monospace';
    ctx.lineWidth = 4;
    ctx.strokeStyle = 'rgba(0,0,0,.85)';
    ctx.strokeText(label, x + 10, y + 28);
    ctx.fillStyle = '#7cffb2';
    ctx.fillText(label, x + 10, y + 28);
  }
  return canvas.toDataURL('image/jpeg', 0.82);
}

function recomputeCloudSmoothing() {
  cloudResults.sort((a, b) => a.end - b.end);
  let active = false;
  for (let index = 0; index < cloudResults.length; index += 1) {
    const current = cloudResults[index];
    const previous = index > 0 ? cloudResults[index - 1] : null;
    const recent = previous ? [previous, current] : [current];
    const votes = recent.reduce((sum, item) => sum + (item.trigger ? 1 : 0), 0);
    if (!active) {
      if (votes >= 1) active = true;
    } else if (recent.length === 2 && votes === 0) {
      active = false;
    }
    current.smoothed = active;
    current.trueCount = votes;
    current.recentCount = recent.length;
  }
}

function cloudEvents() {
  const events = [];
  for (const result of cloudResults) {
    if (!result.smoothed) continue;
    if (events.length && result.start <= events[events.length - 1][1] + 0.05) {
      events[events.length - 1][1] = Math.max(events[events.length - 1][1], result.end);
    } else {
      events.push([result.start, result.end]);
    }
  }
  return events;
}

function updateCloudCard(result) {
  cloudLatestCardEnd = result.end;
  cloudLatestShown = result.end;
  const localActive = Boolean(result.localActive);
  const cloudActive = Boolean(result.cloudDisplay);
  setStateBadge('cloudLocalState', localActive);
  setStateBadge('cloudState', cloudActive);
  const same = localActive === cloudActive;
  setCloudCompare(same ? 'match' : 'conflict', same ? '一致' : '分歧');
}

function cloudCapture(image, frameTime, localActive, localScore) {
  if (!camActive || !state.cloudEnabled) return;
  cloudBuffer.push({time: frameTime, image, active: localActive, score: localScore});
  while (cloudBuffer.length && frameTime - cloudBuffer[0].time > CLOUD_WINDOW_SECONDS) cloudBuffer.shift();
  if (cloudWindowOrigin === null) cloudWindowOrigin = frameTime;
  const elapsed = frameTime - cloudWindowOrigin;
  const ready = cloudLastSend < 0 ? elapsed >= CLOUD_WINDOW_SECONDS : (frameTime - cloudLastSend >= CLOUD_WINDOW_STEP);
  if (ready && cloudBuffer.length >= 2) {
    cloudLastSend = frameTime;
    cloudSubmitWindow(cloudBuffer.slice());
  }
}

function cloudSubmitWindow(frames) {
  if (!camActive || !state.cloudEnabled || !frames.length) return;
  if (cloudPending >= CLOUD_MAX_INFLIGHT) {
    cloudDropped += 1;
    return;
  }
  const token = cloudToken;
  const start = frames[0].time;
  const end = frames[frames.length - 1].time;
  const last = frames[frames.length - 1];
  const localActive = localStable ? localStable.state : false;
  const localScore = last.score;
  const localActiveAtSubmit = Boolean(localActive);
  cloudPending += 1;
  if (cloudLatestCardEnd < 0) setCloudCompare('', '同步中…');
  buildSheet(frames, start).then((image) => fetch('/api/cloud', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({image, window: frames.length}),
  })).then(async (response) => {
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || 'cloud failed');
    return data;
  }).then((data) => {
    if (!camActive || token !== cloudToken) return;
    const result = {
      start, end, trigger: Boolean(data.trigger), smoothed: false, cloudDisplay: false,
      localActive: localActiveAtSubmit, localScore,
    };
    cloudResults.push(result);
    if (cloudResults.length > 1200) cloudResults = cloudResults.slice(-1200);
    recomputeCloudSmoothing();
    drawChart((performance.now() - camStart) / 1000);
    const latest = cloudResults[cloudResults.length - 1];
    if (latest && latest.end >= cloudLatestCardEnd) {
      latest.cloudDisplay = updateStable(cloudStable, Boolean(latest.smoothed), performance.now());
      updateCloudCard(latest);
    }
  }).catch(() => {
    if (!camActive || token !== cloudToken) return;
    if (end >= cloudLatestCardEnd) setCloudCompare('error', '云端暂不可用');
  }).finally(() => {
    cloudPending = Math.max(0, cloudPending - 1);
  });
}

function handStateEmpty(message) {
  return {
    visible: false, count: 0, x: null, y: null, bbox: null, pixel: null, side: null,
    hands: [], video_width: camVideo && camVideo.videoWidth ? camVideo.videoWidth : 0,
    video_height: camVideo && camVideo.videoHeight ? camVideo.videoHeight : 0,
    ts: Date.now(), message: message || '',
  };
}

function updateHandUI(statusOverride) {
  const set = (id, value) => { const node = $(id); if (node) node.textContent = value; };
  if (!handEnabled || handError || !camActive || !handState || !handState.visible) {
    set('handX', '--');
    set('handY', '--');
    return;
  }
  set('handX', Number(handState.x).toFixed(3));
  set('handY', Number(handState.y).toFixed(3));
}

function resetHandState(message, post = false) {
  handState = handStateEmpty(message);
  updateHandUI();
  drawHandOverlay();
  window.dispatchEvent(new CustomEvent('handupdate', {detail: handState}));
  if (post) postHandState(true);
}

function postHandState(force = false) {
  if (!handState) return;
  const now = Date.now();
  if (!force && now - handLastPost < (handState.visible ? 100 : 1000)) return;
  handLastPost = now;
  fetch('/api/hand', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      visible: handState.visible,
      count: handState.count,
      x: handState.x,
      y: handState.y,
      bbox: handState.bbox,
      pixel: handState.pixel,
      side: handState.side,
    }),
  }).catch(() => {});
}

function drawHandOverlay() {
  const canvas = $('handCanvas');
  if (!canvas) return;
  const wrap = canvas.parentElement;
  const width = wrap.clientWidth;
  const height = wrap.clientHeight;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (!camActive || !handState || !handState.visible || !handState.hands || !handState.hands.length) return;
  const vw = camVideo.videoWidth || 1;
  const vh = camVideo.videoHeight || 1;
  const scale = Math.min(width / vw, height / vh);
  const dw = vw * scale;
  const dh = vh * scale;
  const ox = (width - dw) / 2;
  const oy = (height - dh) / 2;
  const px = (x) => ox + x * dw;
  const py = (y) => oy + y * dh;
  const connections = window.HAND_CONNECTIONS || [];
  const hands = handState.hands.slice().sort((a, b) => a.area - b.area);
  for (const hand of hands) {
    const landmarks = hand.landmarks || [];
    ctx.strokeStyle = 'rgba(90, 220, 255, .85)';
    ctx.lineWidth = 2;
    for (const [a, b] of connections) {
      if (!landmarks[a] || !landmarks[b]) continue;
      ctx.beginPath();
      ctx.moveTo(px(landmarks[a].x), py(landmarks[a].y));
      ctx.lineTo(px(landmarks[b].x), py(landmarks[b].y));
      ctx.stroke();
    }
    for (const point of landmarks) {
      ctx.fillStyle = '#dff8ff';
      ctx.beginPath();
      ctx.arc(px(point.x), py(point.y), 3, 0, Math.PI * 2);
      ctx.fill();
    }
    const [x1, y1, x2, y2] = hand.bbox;
    ctx.strokeStyle = 'rgba(90, 220, 255, .95)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(px(x1), py(y1), px(x2) - px(x1), py(y2) - py(y1));
  }
  const primary = handState.hands[0];
  const cx = px(primary.center[0]);
  const cy = py(primary.center[1]);
  ctx.strokeStyle = '#ffd166';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(cx - 12, cy); ctx.lineTo(cx + 12, cy);
  ctx.moveTo(cx, cy - 12); ctx.lineTo(cx, cy + 12);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, cy, 5, 0, Math.PI * 2);
  ctx.stroke();
  const label = 'hand x=' + Number(primary.center[0]).toFixed(3) + ' y=' + Number(primary.center[1]).toFixed(3);
  ctx.font = 'bold 12px ui-monospace, Menlo, monospace';
  ctx.lineWidth = 3;
  ctx.strokeStyle = 'rgba(0,0,0,.85)';
  ctx.strokeText(label, Math.min(width - 170, Math.max(4, px(primary.bbox[0]))), Math.max(16, py(primary.bbox[1]) - 6));
  ctx.fillStyle = '#ffe7a8';
  ctx.fillText(label, Math.min(width - 170, Math.max(4, px(primary.bbox[0]))), Math.max(16, py(primary.bbox[1]) - 6));
}

function onHandResults(results) {
  const list = (results && results.multiHandLandmarks) || [];
  if (!list.length) {
    handState = handStateEmpty('');
    updateHandUI();
    drawHandOverlay();
    window.dispatchEvent(new CustomEvent('handupdate', {detail: handState}));
    postHandState();
    return;
  }
  const hands = [];
  for (let index = 0; index < list.length; index += 1) {
    const points = list[index];
    let x1 = 1, y1 = 1, x2 = 0, y2 = 0;
    for (const point of points) {
      x1 = Math.min(x1, point.x); y1 = Math.min(y1, point.y);
      x2 = Math.max(x2, point.x); y2 = Math.max(y2, point.y);
    }
    x1 = Math.max(0, Math.min(1, x1)); y1 = Math.max(0, Math.min(1, y1));
    x2 = Math.max(0, Math.min(1, x2)); y2 = Math.max(0, Math.min(1, y2));
    const side = (results.multiHandedness && results.multiHandedness[index] && results.multiHandedness[index].label) || '';
    hands.push({
      bbox: [x1, y1, x2, y2],
      center: [(x1 + x2) / 2, (y1 + y2) / 2],
      palm: [points[9].x, points[9].y],
      wrist: [points[0].x, points[0].y],
      side,
      area: Math.max(0, x2 - x1) * Math.max(0, y2 - y1),
      landmarks: points.map((p) => ({x: p.x, y: p.y, z: p.z || 0})),
    });
  }
  hands.sort((a, b) => b.area - a.area);
  const primary = hands[0];
  const vw = camVideo.videoWidth || 0;
  const vh = camVideo.videoHeight || 0;
  handState = {
    visible: true, count: hands.length,
    x: primary.center[0], y: primary.center[1],
    bbox: primary.bbox, pixel: [primary.center[0] * vw, primary.center[1] * vh],
    palm: primary.palm, wrist: primary.wrist, side: primary.side,
    hands, video_width: vw, video_height: vh, ts: Date.now(), message: '',
  };
  handError = '';
  updateHandUI();
  drawHandOverlay();
  window.dispatchEvent(new CustomEvent('handupdate', {detail: handState}));
  postHandState();
}

function setupHands() {
  if (!window.Hands) {
    handError = 'MediaPipe Hands 脚本未加载';
    updateHandUI();
    return;
  }
  try {
    handDetector = new window.Hands({locateFile: (file) => '/hands/' + file});
    handDetector.setOptions({
      maxNumHands: 2, modelComplexity: 1,
      minDetectionConfidence: 0.6, minTrackingConfidence: 0.6,
    });
    handDetector.onResults(onHandResults);
    handReady = true;
    handError = '';
    requestAnimationFrame(handTick);
  } catch (error) {
    handError = error.message || '初始化失败';
    handReady = false;
    updateHandUI();
  }
}

async function handTick() {
  if (camActive && handEnabled && handReady && handDetector && !handBusy && camVideo.readyState >= 2) {
    handBusy = true;
    try {
      await handDetector.send({image: camVideo});
      handError = '';
    } catch (error) {
      handError = error.message || '推理失败';
      updateHandUI();
    } finally {
      handBusy = false;
    }
  }
  setTimeout(() => requestAnimationFrame(handTick), 60);
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(320, Math.round(canvas.clientWidth || 900));
  const height = Math.max(100, Math.round(canvas.clientHeight || 240));
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {ctx, width, height};
}

function chartHistoryEnd(now) {
  let end = Math.max(now || 0, 0);
  for (const point of camPoints) end = Math.max(end, point.t);
  for (const event of camEvents) end = Math.max(end, event.available[1]);
  for (const result of cloudResults) end = Math.max(end, result.end);
  return end;
}

function resetChartScroll() {
  chartFollow = true;
  chartViewStart = 0;
  const slider = $('chartScroll');
  if (!slider) return;
  slider.max = '0';
  slider.value = '0';
  slider.disabled = true;
  $('chartRange').textContent = '等待数据';
}

function syncChartScroll(viewStart, historyEnd) {
  const maxStart = Math.max(0, historyEnd - CHART_WINDOW);
  const slider = $('chartScroll');
  slider.max = String(Math.round(maxStart * 10) / 10);
  slider.value = String(Math.round(viewStart * 10) / 10);
  slider.disabled = maxStart <= 0;
  $('chartRange').textContent = (chartFollow ? '实时' : '历史') + ' @t=' + viewStart.toFixed(1) + '–' + (viewStart + CHART_WINDOW).toFixed(1) + 's';
}

function clearChart() {
  resetChartScroll();
  const canvas = $('chart');
  const {ctx, width, height} = setupCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#0d141c';
  ctx.fillRect(0, 0, width, height);
  ctx.font = '10px ui-monospace, Menlo, monospace';
  ctx.fillStyle = '#7f92a8';
  ctx.fillText('开启摄像头后显示分数与触发，拖动下方滚动条可看历史', 40, 40);
}

function drawChart(now) {
  const canvas = $('chart');
  const {ctx, width, height} = setupCanvas(canvas);
  const pad = {l: 38, r: 14, t: 20, b: 26};
  const top = pad.t;
  const bottom = height - pad.b;
  const historyEnd = chartHistoryEnd(now);
  const maxStart = Math.max(0, historyEnd - CHART_WINDOW);
  if (chartFollow) chartViewStart = maxStart;
  else chartViewStart = Math.min(Math.max(0, chartViewStart), maxStart);
  syncChartScroll(chartViewStart, historyEnd);
  const t0 = chartViewStart;
  const t1 = t0 + CHART_WINDOW;
  const x = (t) => pad.l + ((t - t0) / CHART_WINDOW) * (width - pad.l - pad.r);
  const y = (p) => top + (1 - Math.min(Math.max(p, 0), 1)) * (bottom - top);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#0d141c';
  ctx.fillRect(0, 0, width, height);
  ctx.font = '10px ui-monospace, Menlo, monospace';
  for (const value of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.strokeStyle = '#223040';
    ctx.beginPath();
    ctx.moveTo(pad.l, y(value) + 0.5);
    ctx.lineTo(width - pad.r, y(value) + 0.5);
    ctx.stroke();
    ctx.fillStyle = '#7f92a8';
    ctx.fillText(value.toFixed(2), 6, y(value) + 3);
  }
  for (let tick = Math.ceil(t0 / 5) * 5; tick <= t1 + 0.001; tick += 5) {
    ctx.fillStyle = '#7f92a8';
    ctx.fillText(tick.toFixed(0) + 's', x(tick) - 8, height - 8);
  }
  for (const ev of camEvents) {
    const left = Math.max(t0, ev.available[0]);
    const right = Math.min(t1, ev.available[1]);
    if (right <= left) continue;
    ctx.fillStyle = 'rgba(255, 107, 107, .14)';
    ctx.fillRect(x(left), top, x(right) - x(left), bottom - top);
  }
  if (camActive) {
    const last = camEvents[camEvents.length - 1];
    if (last && last.available[1] >= now && now >= t0) {
      const left = Math.max(t0, last.available[0]);
      const right = Math.min(t1, now);
      if (right > left) {
        ctx.fillStyle = 'rgba(255, 107, 107, .10)';
        ctx.fillRect(x(left), top, x(right) - x(left), bottom - top);
      }
    }
  }
  for (const band of cloudEvents()) {
    const left = Math.max(t0, band[0]);
    const right = Math.min(t1, band[1]);
    if (right <= left) continue;
    ctx.fillStyle = 'rgba(255, 209, 102, .95)';
    ctx.fillRect(x(left), top, x(right) - x(left), 9);
  }
  ctx.strokeStyle = '#5aa9ff';
  ctx.lineWidth = 2;
  ctx.beginPath();
  let started = false;
  for (const point of camPoints) {
    if (point.t < t0 || point.t > t1) continue;
    const px = x(point.t), py = y(point.score);
    if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
  }
  ctx.stroke();
  if (now >= t0 && now <= t1) {
    ctx.strokeStyle = 'rgba(255, 255, 255, .45)';
    ctx.beginPath();
    ctx.moveTo(x(now) + 0.5, top);
    ctx.lineTo(x(now) + 0.5, bottom);
    ctx.stroke();
    ctx.fillStyle = '#dce8f5';
    ctx.fillText('t=' + now.toFixed(2) + 's', Math.min(width - 70, x(now) + 4), top - 7);
  }
  ctx.fillStyle = '#93a4b8';
  ctx.fillText(chartFollow ? '实时 30s 窗口' : '历史 30s 窗口', pad.l + 4, top + 15);
}

function updateEventList() {
  const list = $('eventList');
  list.innerHTML = '';
  if (!camEvents.length) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = camActive ? '还没有触发' : '尚未开启摄像头';
    list.appendChild(li);
    return;
  }
  for (const item of camEvents.slice(-20).reverse()) {
    const li = document.createElement('li');
    li.className = 'alert';
    li.innerHTML = '<span>目标 ' + item.target[0].toFixed(2) + '–' + item.target[1].toFixed(2) +
      ' s <small>· 可用 ' + item.available[0].toFixed(2) + '–' + item.available[1].toFixed(2) + ' s</small></span>' +
      '<span>实时</span>';
    list.appendChild(li);
  }
}

function updateControls() {
  $('preset').value = state.preset;
  $('smoothing').value = state.smoothing;
  $('high').value = state.high;
  $('low').value = state.low;
  $('highVal').textContent = state.high.toFixed(2);
  $('lowVal').textContent = state.low.toFixed(2);
}

function setupPresets() {
  const select = $('preset');
  for (const [key, preset] of Object.entries(PRESETS)) {
    const option = document.createElement('option');
    option.value = key;
    option.textContent = preset.label;
    select.appendChild(option);
  }
}

function applyPreset(name) {
  const preset = PRESETS[name];
  if (!preset) return;
  state.preset = name;
  state.profile = preset.profile;
  state.smoothing = preset.smoothing;
  state.high = preset.high;
  state.low = preset.low;
  updateControls();
  if (camActive) restartCam();
}

function resetSession() {
  const old = camSession;
  camSession = 'web-' + Date.now() + '-' + Math.random().toString(36).slice(2, 8);
  if (old) fetch('/api/reset', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({session_id: old}),
  }).catch(() => {});
}

function restartCam() {
  if (!camActive) return;
  camToken += 1;
  camEvents = [];
  camPoints = [];
  chartFollow = true;
  chartViewStart = 0;
  camStart = performance.now();
  localStable = makeStable(false, 1200, 2);
  cloudStable = makeStable(false, 1200, 2);
  state.lastStartTarget = null;
  setPill('quiet', 'QUIET');
  resetSession();
  resetCloudUI();
  camStep(camToken);
  startCloud();
}

function stopCam() {
  camActive = false;
  camToken += 1;
  if (camStream) {
    for (const track of camStream.getTracks()) track.stop();
    camStream = null;
  }
  camVideo.srcObject = null;
  if (camSession) {
    fetch('/api/reset', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({session_id: camSession}),
    }).catch(() => {});
    camSession = '';
  }
  camVideo.style.display = 'none';
  $('camPlaceholder').style.display = 'flex';
  $('startCamBtn').style.display = '';
  $('stopCamBtn').style.display = 'none';
  setPill('cam', 'CAMERA');
  $('scoreText').textContent = 'score --';
  $('timeText').textContent = 't=0.00s';
  $('alertText').textContent = '';
  camEvents = [];
  camPoints = [];
  state.localActive = false;
  state.localScore = null;
  state.lastStartTarget = null;
  localStable = makeStable(false, 1200, 2);
  cloudStable = makeStable(false, 1200, 2);
  setPill('quiet', 'QUIET');
  cloudToken += 1;
  resetCloudUI('摄像头已停止');
  resetHandState('摄像头已停止', true);
  updateEventList();
  clearChart();
}

async function camStep(token) {
  if (!camActive || token !== camToken) return;
  const started = performance.now();
  if (camVideo.readyState < 2 || !camVideo.videoWidth) {
    setTimeout(() => camStep(token), 120);
    return;
  }
  const canvas = document.createElement('canvas');
  const cw = 640;
  const ch = Math.max(1, Math.round(cw * camVideo.videoHeight / camVideo.videoWidth));
  canvas.width = cw;
  canvas.height = ch;
  canvas.getContext('2d').drawImage(camVideo, 0, 0, cw, ch);
  const image = canvas.toDataURL('image/jpeg', 0.8);
  const frameTime = (performance.now() - camStart) / 1000;
  try {
    const response = await fetch('/api/frame', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        session_id: camSession, profile: state.profile, smoothing: state.smoothing,
        high: state.high, low: state.low, image, frame_time: frameTime,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'frame failed');
    if (!camActive || token !== camToken) return;
    const now = (performance.now() - camStart) / 1000;
    if (data.score !== null && data.score !== undefined) camPoints.push({t: frameTime, score: data.score});
    if (camPoints.length > 3600) camPoints = camPoints.slice(-3600);
    for (const ev of (data.events || [])) {
      camEvents.push({target: ev, available: [ev[0] + LOOK_SEC, ev[1] + LOOK_SEC]});
    }
    if (camEvents.length > 300) camEvents = camEvents.slice(-300);
    $('scoreText').textContent = data.score === null ? 'score --' : 'score ' + Number(data.score).toFixed(3);
    $('timeText').textContent = 't=' + now.toFixed(2) + 's';
    state.localActive = Boolean(data.active);
    state.localScore = data.score === null || data.score === undefined ? null : Number(data.score);
    if (data.start_target !== null && data.start_target !== undefined) state.lastStartTarget = Number(data.start_target);
    const displayActive = updateStable(localStable, state.localActive, performance.now());
    if (displayActive) {
      setPill('alert', 'EATING');
      $('alertText').textContent = state.lastStartTarget !== null ? 'TRIGGER 目标起点 ' + state.lastStartTarget.toFixed(2) + 's' : '已触发';
    } else {
      setPill('quiet', 'QUIET');
      $('alertText').textContent = camEvents.length ? '当前无触发；事件数 ' + camEvents.length : '当前无触发';
    }
    $('health').textContent = '端侧推理 · ' + (data.device === 'rk3588' ? 'RK3588' : (data.device || 'MPS').toUpperCase());
    $('health').className = 'badge ok';
    cloudCapture(image, frameTime, displayActive, state.localScore);
    drawChart(now);
    updateEventList();
  } catch (error) {
    if (!camActive || token !== camToken) return;
    setPill('cam', 'CAMERA');
    $('alertText').textContent = '推理失败：' + error.message;
  }
  const elapsed = performance.now() - started;
  if (camActive && token === camToken) setTimeout(() => camStep(token), Math.max(80, 500 - elapsed));
}

async function enterCam() {
  $('startCamBtn').style.display = 'none';
  $('stopCamBtn').style.display = '';
  setPill('cam', 'CAMERA');
  $('alertText').textContent = '等待浏览器授权摄像头';
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('当前浏览器不支持摄像头或不是 localhost/HTTPS');
    }
    camStream = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 1280}, height: {ideal: 720}}, audio: false});
    camVideo.srcObject = camStream;
    await camVideo.play();
    camVideo.style.display = 'block';
    $('camPlaceholder').style.display = 'none';
    camActive = true;
    camToken += 1;
    camEvents = [];
    camPoints = [];
    camStart = performance.now();
    localStable = makeStable(false, 1200, 2);
    cloudStable = makeStable(false, 1200, 2);
    state.lastStartTarget = null;
    state.localActive = false;
    state.localScore = null;
    setPill('quiet', 'QUIET');
    resetSession();
    $('health').textContent = '正在加载…';
    $('health').className = 'badge';
    camEvents = [];
    updateEventList();
    resetHandState('等待手部检测');
    camStep(camToken);
    startCloud();
  } catch (error) {
    camActive = false;
    camVideo.style.display = 'none';
    $('camPlaceholder').style.display = 'flex';
    $('startCamBtn').style.display = '';
    $('stopCamBtn').style.display = 'none';
    setPill('cam', 'CAMERA');
    $('alertText').textContent = '无法打开摄像头：' + error.message;
    cloudToken += 1;
    resetCloudUI('摄像头未开启，云端对比未启动。');
    resetHandState('摄像头未开启', true);
  }
}

async function checkHealth() {
  try {
    const response = await fetch('/api/health');
    const data = await response.json();
    const edge = data.backend === 'rk3588' || data.edge_backend === 'rk3588';
    $('health').textContent = (edge ? '端侧 RK3588' : (data.device || 'mps').toUpperCase()) + (data.encoder_loaded ? ' · 就绪' : ' · 待加载');
    $('health').className = 'badge ' + (data.ok ? 'ok' : 'err');
    const note = $('edgeNote');
    if (note) {
      note.textContent = edge
        ? '当前端侧推理运行在 RK3588 板端（base-384 RKNN FP16，单帧约 0.38 到 0.53 秒）；云端请求由本机转发。'
        : '当前端侧推理运行在本机 Mac（MPS）；RK3588 板端暂未连通。';
    }
    if (data.cloud_configured === false) {
      $('cloudToggle').checked = false;
      $('cloudToggle').disabled = true;
      state.cloudEnabled = false;
      resetCloudUI('云端对比未启用');
    }
  } catch (error) {
    $('health').textContent = '服务不可用';
    $('health').className = 'badge err';
    const note = $('edgeNote');
    if (note) note.textContent = '无法确认端侧推理位置。';
  }
}

function bind() {
  camVideo = $('camVideo');
  $('preset').addEventListener('change', (event) => applyPreset(event.target.value));
  $('smoothing').addEventListener('change', (event) => {
    state.smoothing = event.target.value;
    if (camActive) restartCam();
  });
  $('high').addEventListener('input', (event) => {
    state.high = Number(event.target.value);
    $('highVal').textContent = state.high.toFixed(2);
  });
  $('high').addEventListener('change', () => { if (camActive) restartCam(); });
  $('low').addEventListener('input', (event) => {
    state.low = Number(event.target.value);
    $('lowVal').textContent = state.low.toFixed(2);
  });
  $('low').addEventListener('change', () => { if (camActive) restartCam(); });
  $('applyBtn').addEventListener('click', () => { if (camActive) restartCam(); });
  $('cloudToggle').addEventListener('change', (event) => {
    state.cloudEnabled = event.target.checked;
    if (!state.cloudEnabled) {
      cloudToken += 1;
      setStateBadge('cloudLocalState', localStable ? localStable.state : false);
      setStateBadge('cloudState', false);
      setCloudCompare('', '云端对比已关闭');
    } else if (camActive) {
      startCloud();
    } else {
      resetCloudUI();
    }
  });
  $('startCamBtn').addEventListener('click', enterCam);
  $('stopCamBtn').addEventListener('click', stopCam);
  $('chartScroll').addEventListener('input', (event) => {
    chartFollow = false;
    chartViewStart = Number(event.target.value);
    drawChart((performance.now() - camStart) / 1000);
  });
  $('chartLiveBtn').addEventListener('click', () => {
    chartFollow = true;
    drawChart((performance.now() - camStart) / 1000);
  });
  $('handToggle').addEventListener('change', (event) => {
    handEnabled = event.target.checked;
    if (!handEnabled) {
      resetHandState('手部检测已关闭', true);
    } else {
      updateHandUI();
      postHandState(true);
    }
  });
  window.addEventListener('resize', () => { if (camActive) drawChart((performance.now() - camStart) / 1000); drawHandOverlay(); });
  document.addEventListener('keydown', (event) => { if (event.key === 'Escape' && camActive) stopCam(); });
}

function init() {
  setupPresets();
  bind();
  state.preset = 'base';
  state.profile = 'default';
  state.smoothing = 'ema:0.3';
  state.high = 0.90;
  state.low = 0.65;
  updateControls();
  setPill('cam', 'CAMERA');
  updateEventList();
  clearChart();
  state.cloudEnabled = $('cloudToggle').checked;
  handEnabled = $('handToggle').checked;
  updateHandUI();
  window.getHandState = () => handState;
  localStable = makeStable(false, 1200, 2);
  cloudStable = makeStable(false, 1200, 2);
  state.lastStartTarget = null;
  resetHandState('等待摄像头');
  setupHands();
  resetCloudUI();
  checkHealth();
}

init();
