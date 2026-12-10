"use strict";
const $ = id => document.getElementById(id),
  val = id => $(id).value,
  show = (id, on) => $(id).hidden = !on;
const set = (id, text) => $(id).textContent = text,
  opts = (id, list, blank) => {
    const old = val(id),
      all = list.map(x => new Option(x, x));
    if (blank) all.unshift(new Option(blank, ""));
    $(id).replaceChildren(...all);
    if (all.some(o => o.value === old)) $(id).value = old;
  };
let files = {},
  s = {},
  current = "run",
  signature = "",
  timer, stream = "",
  retries = 0;

function live(k) {
  return s.jobs?.[k]?.code === null
}

function notice(t) {
  set("toast", t);
  show("toast", true);
  clearTimeout(timer);
  timer = setTimeout(() => show("toast", false), 4600)
}
async function post(url, data) {
  const r = await fetch("/api/" + url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Cobot": "sim"
    },
    body: JSON.stringify(data)
  });
  const result = await r.json();
  if (!r.ok) {
    const msg = typeof result.detail === "string" ? result.detail : JSON.stringify(result.detail);
    notice(msg);
    throw Error(msg)
  }
  return result;
}

function act(op, params = {}) {
  if (op === "discard" && !confirm("放弃这一轮未保存的示教？")) return;
  if (op === "rf") $("log").value = "rf";
  if (op === "model") $("log").value = "model";
  return post("action", {
    op,
    ...params
  }).then(() => {
    notice("已发送操作，请查看运行状态");
    if (op === "save") setTimeout(refresh, 1000)
  });
}

const localEndpoint = "ws://127.0.0.1:8000";
const cubeScene = {
  task: "cube_placement", label: "方块搬运",
  prompt: "Pick up the cube on the left and put it in the target area on the right.",
  help: $("placementHelp").textContent
};
const objectScenes = {
  "potato-plate": {
    task: "potato_placement", label: "土豆放入浅盘",
    prompt: "Pick up the potato on the left and put it in the plate on the right.",
    help: "土豆需先被提起，放到盘底后双臂撤离并稳定 0.5 秒。中心落入检查土豆中心，完全落入要求整个轮廓在盘沿内。"
  },
  "duck-cup": {
    task: "duck_placement", label: "小黄鸭放入蓝杯",
    prompt: "Pick up the yellow rubber duck on the left and put it into the blue cup on the right.",
    help: "小黄鸭需先被提起，落到杯底且低于杯沿，双臂撤离后稳定 0.5 秒。中心落入检查鸭身中心，完全落入要求整个轮廓在杯口内。"
  }
};
const selectedScene = () => objectScenes[val("layout")] || cubeScene;
const promptKey = () => "cobot.sim." + selectedScene().task + ".prompt";
function webPrompt() {
  try { return localStorage.getItem(promptKey())?.trim() || selectedScene().prompt; }
  catch { return selectedScene().prompt; }
}
function saveWebPrompt() {
  const text = val("prompt").trim();
  try {
    if (text && text !== selectedScene().prompt) localStorage.setItem(promptKey(), text);
    else localStorage.removeItem(promptKey());
  } catch { /* The field still works when browser storage is unavailable. */ }
}
$("prompt").value = webPrompt();
$("prompt").oninput = saveWebPrompt;
function modelInfo() {
  const local = val("endpoint").trim() === localEndpoint && live("model") && s.model;
  const id = local || val("model");
  const profile = files.models?.[id];
  if (!profile) return;
  if (local && val("model") !== id) {
    $("model").value = id;
    set("modelInfo", JSON.stringify(profile, null, 2));
  }
  const source = local ? "已加载 " + id : "所选模型 " + id + "，服务端权重未核实";
  const scene = val("layout") === "original" ? "原始布局" : "手柄示教布局，双臂准备姿态";
  const scope = !profile.task ? "训练任务未登记。" : profile.task === selectedScene().task ?
    "模型与场景任务一致。" : "跨任务测试。成功率只统计当前场景的放置结果，不能衡量模型原任务的表现。";
  const text = source + " · " + (profile.task_label || profile.task || "未知任务") +
    "。仿真场景为" + selectedScene().label + "（" + scene + "）。" + scope;
  if ($("taskScope").textContent !== text) set("taskScope", text);
}
let serviceCheck = 0;
async function checkService(waitForLoad = false) {
  const id = ++serviceCheck, endpoint = val("endpoint").trim();
  const deadline = Date.now() + 180000;
  set("modelState", waitForLoad ? "正在加载模型，等待 RTC 握手…" : "正在检查连接…");
  while (id === serviceCheck) {
    try {
      const response = await fetch("/api/probe", {
        method: "POST", headers: {"Content-Type": "application/json", "X-Cobot": "sim"},
        body: JSON.stringify({endpoint})
      });
      const result = await response.json();
      if (id !== serviceCheck) return;
      if (response.ok && result.ready) {
        set("modelState", "服务已就绪 · RTC v" + result.version + " · 可以启动推理");
        return;
      }
      if (!waitForLoad || Date.now() >= deadline || (s.jobs?.model && !live("model"))) {
        set("modelState", result.detail || "连接未成功，请检查模型日志");
        return;
      }
    } catch {
      if (id === serviceCheck) set("modelState", "控制台连接中断，请重新检查服务");
      return;
    }
    await new Promise(resolve => setTimeout(resolve, 2000));
  }
}
async function loadLocal() {
  const prompt = val("prompt").trim();
  if (!prompt) return notice("请先填写网页推理指令");
  await act("model", {on:true, model:val("model"), prompt});
  $("endpoint").value = localEndpoint;
  await checkService(true);
}
async function unloadLocal() {
  serviceCheck++;
  await act("model");
  set("modelState", "本地模型已卸载");
}
$("endpoint").oninput = () => {
  serviceCheck++;
  set("modelState", "地址已更改，请检查服务");
};

function review() {
  const cameras = {};
  for (const k of names.slice(3)) {
    if ($(k + "On").checked) cameras[k] = {
      width: +val(k + "Width"),
      hz: +val(k + "Hz"),
      record: $(k + "Record").checked
    };
  }
  act("review", {
    on: $("rev").checked,
    cameras: $("perCamera").checked ? cameras : null,
    width: +val("width"),
    hz: +val("hz"),
    record: $("reviewSave").checked
  })
}

function dataJob(op) {
  $("log").value = "data";
  act(op, {
    episode: val("episode"),
    ...(op === "export" ? {model: val("exportModel")} : {})
  })
}
async function checkTeaching() {
  const path = val("episode");
  if (!path) return notice("请选择手柄录制文件");
  show("teachingStats", true);
  set("teachingStats", "正在检查轨迹和相机画面…");
  try {
    const res = await fetch("/api/teaching?path=" + encodeURIComponent(path));
    const report = await res.json();
    if (val("episode") !== path) return;
    if (!res.ok) throw new Error(report.detail);
    const lines = [
      report.frames + " 帧 · 有效轨迹 " + report.duration_s.toFixed(1) + " 秒 · 双臂同时使能 " + report.both_enabled + " 帧",
      "记录频率 " + report.fps + " Hz · 操作时实际中位帧率 " + (report.active_median_fps?.toFixed(1) ?? "—") + " FPS"
    ];
    for (const [side, arm] of [["左臂", report.left], ["右臂", report.right]]) {
      lines.push("", side + " · 使能 " + arm.enabled + " 帧 · 夹爪 " + arm.gap_mm.map(g => Math.abs(g).toFixed(1)).join("～") + " mm");
      if (arm.trigger_range) lines.push("扳机输入 " + arm.trigger_range.map(t => Math.round(t * 100) + "%").join("～"));
      if (arm.off_target_changes) lines.push("未使能时目标发生变化 " + arm.off_target_changes + " 帧");
      if (!arm.limits) lines.push("这段录制未记录限位原因");
      else if (!arm.limits.length) lines.push("未触发限位");
      else for (const l of arm.limits) lines.push(l.frames + " 帧 · " + l.reason);
    }
    set("teachingStats", lines.join("\n"));
  } catch (e) {
    if (val("episode") === path) set("teachingStats", e.message);
  }
}
const resource = path => "/api/file?path=" + encodeURIComponent(path);
const sections = ["run", "pads", "teach", "policy", "ppo", "files", "cal"];

function page(name, reportPath) {
  if (current === "files" && name !== "files") $("movie").pause();
  current = name;
  for (const el of document.querySelectorAll("nav button")) {
    el.classList.toggle("active", el.dataset.page === name);
    if (el.dataset.page === name) set("title", el.textContent)
  }
  for (const id of sections.slice(1)) show(id, name === id);
  show("work", ["run", "teach", "policy", "ppo"].includes(name));
  show("monitor", name !== "ppo");
  if (name === "teach") $("mode").value = "gamepad";
  if (name === "policy") $("mode").value = "policy";
  if (name === "ppo" && !["train", "evaluate"].includes(val("mode"))) $("mode").value = "train";
  if (name === "files" || name === "cal") refresh(reportPath);
  mode(false);
}

function mode(go = true) {
  let m = val("mode");
  if (go) {
    const tab = ({
      gamepad: "teach",
      policy: "policy",
      train: "ppo",
      evaluate: "ppo"
    })[m] || "run";
    if (tab !== current) page(tab)
  }
  show("replayRow", m === "replay");
  show("policySettings", m === "policy");
  $("seed").disabled = m === "replay";
  const ppo = ["train", "evaluate"].includes(m);
  for (const k of ["layout", "episodes", "videos"]) $(k).disabled = ppo;
  $("episodes").disabled ||= m === "gamepad";
  $("videos").disabled ||= m === "gamepad";
  $("gui").disabled = m === "keyboard";
  if (m === "keyboard") $("gui").checked = true;
  set("tips", ppo ? "PPO 仅训练前左臂。评测使用连续的 20 个种子。" : m === "gamepad" ? "手柄需先校准并绑定。启动后可自由练习，再手动录制。" : m === "replay" ? "使用录制内的初始状态和布局。" : "启动时读取配置，运行期间可暂停或停止。");
}
async function start() {
  const job = {};
  for (const k of ["mode", "device", "layout", "replay", "endpoint", "checkpoint"]) job[k] = val(k);
  for (const k of ["seed", "episodes", "envs", "iterations", "observe", "steps", "horizon"]) job[k] = +val(k);
  for (const k of ["gui", "randomized", "videos", "rtc", "compact", "pregrasp", "fixed_lr", "warmstart"]) job[k] = $(k).checked;
  if (job.mode === "replay") delete job.seed;
  if (val("lr")) job.lr = +val("lr");
  $("log").value = "sim";
  if (job.mode === "policy") {
    if (!$("policySeconds").reportValidity()) return;
    job.policy_seconds = +val("policySeconds");
    if (!Number.isSafeInteger(job.policy_seconds) || job.policy_seconds < 1)
      return notice("每轮推理时长请填写正整数秒");
    job.endpoint = job.endpoint.trim();
    job.prompt = val("prompt").trim();
    if (!job.prompt) return notice("请先选择或填写本次推理指令");
  }
  try {
    await post("start", job);
  } catch (e) {
    if (job.mode === "policy") set("modelState", e.message);
    return;
  }
  if (job.mode === "gamepad") page("teach");
  notice("任务已提交")
}
const library = recordingLibrary();
let refreshId = 0;
async function refresh(reportPath) {
  const id = ++refreshId;
  const listing = await (await fetch("/api/files")).json();
  if (id !== refreshId) return;
  files = listing;
  opts("replay", files.replay);
  opts("caldata", files.episodes);
  opts("checkpoint", files.checkpoints, "新建训练");
  opts("model", Object.keys(files.models));
  opts("exportModel", Object.keys(files.models));
  if (current === "files") library.configure(files, reportPath);
  $("model").onchange();
  displayMedia()
}

// Decode complete parts ourselves. A stalled multipart <img> can have a
// non-zero naturalWidth indefinitely, even when the connection has closed.
let previewController, lastPicture = 0, pictureURL = "", paintID = 0;
let monitoredJob = "";
function stopPreview() {
  previewController?.abort();
  paintID++;
  stream = "";
  lastPicture = 0;
  $("live").removeAttribute("src");
  if (pictureURL) URL.revokeObjectURL(pictureURL);
  pictureURL = "";
}

async function playPreview(view) {
  previewController?.abort();
  const controller = previewController = new AbortController();
  stream = view;
  const signal = controller.signal;
  const tick = () => performance.now();
  let lastData = tick();
  const watchdog = setInterval(() => {
    const idle = ["holding", "paused", "ended", "input_lost"].includes(s.sim?.state);
    if (idle && pictureURL) lastData = tick();
    if (tick() - lastData > 2800) controller.abort();
  }, 400);
  try {
    const response = await fetch("/api/view/" + view, {signal, cache: "no-store"});
    if (!response.ok) throw Error("preview unavailable");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = new Uint8Array(0), length = 0;
    while (!signal.aborted) {
      const {value, done} = await reader.read();
      if (done) break;
      if (signal.aborted) return;
      const bytes = new Uint8Array(buffer.length + value.length);
      bytes.set(buffer);
      bytes.set(value, buffer.length);
      buffer = bytes;
      let newest;
      for (;;) {
        if (!length) {
          const head = decoder.decode(buffer.subarray(0, 512));
          const end = head.indexOf("\r\n\r\n");
          if (end < 0) {
            if (buffer.length > 512) throw Error("invalid header");
            break;
          }
          length = Number(head.slice(0, end).match(/Content-Length: *(\d+)/i)?.[1]);
          if (!length || length > 4194304) throw Error("invalid JPEG length");
          buffer = buffer.subarray(end + 4);
        }
        if (buffer.length < length) break;
        newest = buffer.subarray(0, length);
        buffer = buffer.subarray(length);
        length = 0;
      }
      if (!newest) continue;
      lastData = tick();
      const id = ++paintID;
      const url = URL.createObjectURL(new Blob([newest], {type:"image/jpeg"}));
      const image = new Image();
      image.src = url;
      image.decode().then(() => {
        if (id !== paintID || signal.aborted) return URL.revokeObjectURL(url);
        const old = pictureURL;
        $("live").src = pictureURL = url;
        lastPicture = tick();
        if (old) URL.revokeObjectURL(old);
      }).catch(() => URL.revokeObjectURL(url));
    }
  } catch (err) {
    if (!signal.aborted) set("source", "画面中断，正在重连…");
  } finally {
    clearInterval(watchdog);
    controller.abort();
    setTimeout(() => {
      if (stream === view && previewController === controller) playPreview(view);
    }, 350);
  }
}

function displayMedia() {
  if (!files.videos) return;
  let view = val("view"),
    on = s.available?.includes(view) && live("sim") && !$("work").hidden && current !== "ppo";
  if (on) {
    monitoredJob = s.jobs.sim.log;
    if (stream !== view) {
      stopPreview();
      playPreview(view);
    }
    const state = s.sim?.state;
    const note = {holding:"已保持 · 按住使能键继续", paused:"已暂停", ended:"等待保存", input_lost:"输入中断"}[state];
    const count = s.sim?.recording ? " · " + s.sim.frames + " 帧" :
      Number.isFinite(s.sim?.tick) ? " · 仿真步 " + s.sim.tick : "";
    const stale = performance.now() - lastPicture > 1800;
    set("source", !pictureURL ? "正在接收画面…" : (note || (stale ? "画面延迟 · 检查连接" : "● 实时")) + count);
  } else {
    if (stream) stopPreview();
    const clip = {three: "three_camera_view.mp4", six: "six_view.mp4"}[view] || "video_1000/" + view + ".mp4";
    let demo = files.videos.find(x => x.endsWith("/cube/center-left/" + clip));
    if (!demo) demo = files.videos.find(x => x.endsWith("center-left-" + view + "-view.mp4"));
    if (!demo) demo = files.videos.find(x => x.endsWith("cube-center-left/video_1000/" + view + ".mp4"));
    const finished = monitoredJob && monitoredJob === s.jobs?.sim?.log && !live("sim");
    const available = !!demo && !live("sim") && !finished;
    if (available && $("demo").getAttribute("src") !== resource(demo)) {
      $("demo").poster = "/api/poster?path=" + encodeURIComponent(demo);
      $("demo").src = resource(demo);
    }
    show("demo", available);
    show("empty", !available);
    const ended = s.jobs?.sim?.code ? "任务异常结束，请查看仿真日志" : "本次任务已结束";
    const waiting = live("sim") && s.available?.includes("three") ?
      "此视角未开启，请应用观察相机设置或切回三相机" : "等待仿真画面";
    set("empty", finished ? ended : waiting);
    set("source", available ? "历史录像 · center-left" : finished ? "已停止实时监控" : "等待画面");
  }
  if (on) {
    show("demo", false);
    show("empty", false);
    $("demo").pause()
  }
  show("live", on && !!pictureURL);
}
const keyNames = {
  enable: "使能",
  fine: "精细",
  zero: "归零",
  grip: "夹爪",
  switch: "切臂",
  mode: "升降 / 归零"
};

function makePad(p) {
  const card = document.createElement("article");
  card.id = "card" + p.id;
  card.innerHTML = '<h2></h2><p class="uid"></p><div class="row"><select><option value="">未绑定</option><option value="left">左臂</option><option value="right">右臂</option><option value="single">单柄切臂</option></select><button>绑定</button></div><canvas width="420" height="160"></canvas><pre></pre><div class="row controls"></div><progress max="5" value="0"></progress><p class="note"></p><details><summary>灵敏度及键位</summary><div class="form"></div><p>按键代码见上方实时输入。rt / lt 为模拟扳机，TL / TR 为肩键。</p><button>保存映射</button></details>';
  const el = q => card.querySelector(q),
    send = (op, data) => post("pad", {
      id: p.id,
      op,
      ...data
    });
  el("h2").textContent = ({
    xbox: "Xbox",
    joyL: "Joy-Con 左",
    joyR: "Joy-Con 右",
    g7: "GameSir G7 Pro"
  })[p.kind];
  el(".uid").textContent = p.id;
  el("select").value = p.slot;
  el("button").onclick = () => send("bind", {
    slot: el("select").value
  });
  const operations = {
    center: "① 松开采中心",
    range: "② 保存满行程",
    bias: "③ 静置 5 秒",
    zero: "④ 握持归零"
  };
  for (const [op, text] of Object.entries(operations)) {
    if (!p.imu && ["bias", "zero"].includes(op)) continue;
    let b = document.createElement("button");
    b.textContent = text;
    b.dataset.op = op;
    b.onclick = () => send(op);
    el(".controls").append(b)
  }
  const inputs = {};
  for (const [key, v] of Object.entries({
      gain: p.profile.gain,
      dead: p.profile.dead,
      ...p.profile.keys
    })) {
    const label = document.createElement("label"),
      input = document.createElement("input");
    label.textContent = keyNames[key] || ({
      gain: "旋转增益",
      dead: "死区"
    })[key];
    input.value = v;
    inputs[key] = input;
    label.append(input);
    el(".form").append(label)
  }
  el("details button").onclick = () => send("settings", {
    gain: +inputs.gain.value,
    dead: +inputs.dead.value,
    keys: Object.fromEntries(Object.keys(p.profile.keys).map(k => [k, inputs[k].value]))
  });
  return card
}

function drawPad(c, p) {
  const ctx = c.getContext("2d"),
    [x, y, z, w] = p.quat;
  ctx.clearRect(0, 0, 420, 160);
  const rot = [
    [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
    [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
    [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]
  ];
  const project = a => [114 + (a[0] * .58 - a[1]) * 58, 92 - (a[2] + a[0] * .52 + a[1] * .28) * 58];
  ctx.lineWidth = 3;
  ctx.font = "bold 13px system-ui";
  rot.forEach((v, i) => {
    const end = project(v);
    ctx.strokeStyle = ctx.fillStyle = ["#db7353", "#1d9676", "#367bbb"][i];
    ctx.beginPath();
    ctx.moveTo(114, 92);
    ctx.lineTo(...end);
    ctx.stroke();
    ctx.fillText("XYZ" [i], end[0] + 3, end[1])
  });
  ctx.fillStyle = "#44636b";
  ctx.fillText(p.imu ? "相对姿态" : "摇杆方向", 14, 21);
  ctx.beginPath();
  ctx.arc(273, 76, 42, 0, Math.PI * 2);
  ctx.strokeStyle = "#c0d8d6";
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(273 + 39 * (p.axes.x || 0), 76 + 39 * (p.axes.y || 0), 7, 0, Math.PI * 2);
  ctx.fillStyle = "#137b69";
  ctx.fill();
  ctx.fillRect(353, 119, 19, -88 * p.grip);
  ctx.fillText(Math.round(100 * p.grip) + "%", 350, 137);
  ctx.fillText(p.z_mode ? "Z 升降" : "XY 平移", 246, 140)
}

function devices() {
  const pads = s.controllers?.devices || [],
    sig = JSON.stringify([s.controllers?.generation, pads.map(p => [p.id, p.slot])]);
  if (sig !== signature) {
    signature = sig;
    $("devices").replaceChildren(...pads.map(makePad));
    if (!pads.length) set("devices", "未检测到可读手柄。请检查工作站连接和下方节点权限。");
    set("nodes", JSON.stringify({
      receiver: s.gpu?.rf,
      devices: s.controllers?.nodes || []
    }, null, 2))
  }
  const bound = pads.filter(p => p.slot);
  const pending = bound.filter(p => !p.ready).map(p => (p.slot === "left" ? "左臂" : p.slot === "right" ? "右臂" : "单柄") + " · " + (p.pending || p.note || "待校准"));
  set("padnote", s.controllers?.message || (!bound.length ? "请选择机械臂并点绑定" : pending.join("，") || "已绑定的手柄全部就绪，可启动示教。"));
  set("rf", live("rf") ? "释放 G7 Pro 接口" : "连接 G7 Pro 六轴");
  const receiver = s.gpu?.rf || [];
  const g7Hid = s.controllers?.nodes?.some(n => n.vid === "3537" && n.pid === "1022");
  const g7 = pads.find(p => p.kind === "g7" && p.imu);
  const g7Info = live("rf") ? (g7?.fresh ?
    "G7 Pro 六轴已连接 · " + g7.hz + " Hz · " + (g7.ready ? "示教就绪" : g7.pending || "等待校准") :
    "遥测进程已启动，正在等待 G7 Pro 的六轴数据。请检查手柄电源和连接模式。") : receiver.length ?
    receiver.map(d => d.path + (d.access ? " 已授权，点击「连接 G7 Pro 六轴」开始读取" : " · 在项目目录执行 bash tools/g7-access.sh" +
      (d.pid === "10a7" ? " --wired" : ""))).join(" · ") :
    g7Hid ? "当前为 1022 兼容模式。本机实测可以读取摇杆，未收到六轴遥测。请先检查连接模式。" : "";
  set("g7Status", g7Info);
  show("g7Status", Boolean(g7Info));
  for (const p of pads) {
    const el = q => $("card" + p.id).querySelector(q);
    drawPad(el("canvas"), p);
    for (const button of el(".controls").querySelectorAll("button")) {
      if (["zero", "bias"].includes(button.dataset.op)) button.disabled = !p.fresh;
    }
    el("pre").textContent = [(p.ready ? "就绪" : "待校准") + " · " + (p.enabled ? "使能" : "保持") + (p.imu ? " · " + p.hz + " Hz" : "") + " · " + (p.slot === "single" ? (p.side ? "右臂" : "左臂") : p.slot), p.buttons.join(" ") || "未按键", Object.entries(p.axes).map(([k, v]) => k + " " + v.toFixed(2)).join("   "), p.imu ? "ω " + p.gyro.map(v => v.toFixed(3)).join("  ") + "   g " + p.accel.map(v => v.toFixed(2)).join("  ") : ""].join("\n");
    el("progress").value = p.progress;
    el("progress").hidden = p.phase !== "bias";
    el(".note").textContent = p.pending || p.note || (p.imu && !p.fresh ? "等待六轴信号" : "")
  }
}

function chart() {
  let history = s.sim?.history || [],
    el = $("curve"),
    c = el.getContext("2d");
  c.clearRect(0, 0, 720, 190);
  c.fillStyle = "#476367";
  c.fillText("平均奖励 · " + history.length + " 次迭代", 16, 22);
  let r = history.map(p => p.reward).filter(v => v != null);
  if (r.length) {
    let lo = Math.min(...r),
      hi = Math.max(...r);
    c.beginPath();
    r.forEach((v, i) => c.lineTo(15 + i * 685 / Math.max(1, r.length - 1), 170 - 130 * (v - lo) / Math.max(.001, hi - lo)));
    c.lineWidth = 2;
    c.strokeStyle = "#198872";
    c.stroke()
  }
  set("loss", JSON.stringify(history.at(-1) || {}));
  const a = s.sim;
  show("scene", !!a.links);
  if (!a.links) return;
  c = $("scene").getContext("2d");
  c.clearRect(0, 0, 720, 240);
  for (let i = 0; i < 2; i++) {
    const xy = p => [i * 360 + 15 + 360 * (p[0] - .15), 220 - 340 * (p[1 + i] - (i ? .7 : 0))];
    c.fillStyle = "#45616b";
    c.fillText("环境 " + a.observe + (i ? " · 侧视" : " · 俯视"), i * 360 + 15, 20);
    c.lineWidth = 7;
    c.strokeStyle = "#19545c";
    c.beginPath();
    a.links.forEach(p => c.lineTo(...xy(p)));
    c.stroke();
    for (const [pt, color] of [
        [a.goal, "#41b887"],
        [a.cube, "#3285d0"]
      ]) {
      c.fillStyle = color;
      c.fillRect(...xy(pt), 14, 14)
    }
  }
}

function placementRate(stats, kind) {
  const n = stats.attempts;
  return n ? stats[kind + "_successes"] + "/" + n + " · " +
    (100 * stats[kind + "_success_rate"]).toFixed(1) + "%" : "—";
}

function update() {
  const a = s.sim || {},
    g = s.gpu || {},
    busy = live("sim");
  const st = {
    running: "运行中",
    paused: "已暂停",
    practice: "自由练习",
    holding: "保持",
    input_lost: "等待使能",
    ended: "待保存",
    recording: "录制中"
  };
  set("n", s.controllers?.devices?.length || 0);
  const state = a.placement && a.state === "ended" ? "正在汇总" : st[a.state];
  set("state", busy ? (state || "启动中") : s.jobs?.sim?.code ? "任务异常" : "待机");
  const stats = a.placement;
  show("placementLive", Boolean(stats));
  show("showPlacementReport", Boolean(stats && s.jobs?.sim?.code === 0));
  if (stats) {
    const inProgress = busy && a.state !== "ended";
    const progress = inProgress ? "第 " + (stats.attempts + 1) + "/" + stats.total + " 轮 · " +
      (a.tick / a.target_fps).toFixed(1) + "/" + stats.seconds + " 秒" :
      "上次推理 · 已统计 " + stats.attempts + "/" + stats.total + " 轮";
    set("placementProgress", progress);
    set("centerRate", placementRate(stats, "center"));
    set("fullRate", placementRate(stats, "full"));
  }
  set("gpu", g.free ? Math.round(g.free / 1024 * 10) / 10 + " GB" : "不可用");
  set("fps", busy && a.fps != null ? a.fps + " FPS" : "—");
  set("speed", busy && a.speed != null ? a.speed + " ×" : "—");
  let warnings = [g.error?.includes("mismatch") ? "NVIDIA 内核模块与用户态库版本不一致，仿真暂不可用。手柄校准和离线工具仍可用。" : g.error, ...busy ? a.warnings || [] : [], s.jobs?.rf?.code ? "接收器连接失败，请查看 G7 Pro 日志" : "", !live("pads") ? "输入服务离线" : ""].filter(Boolean);
  set("alert", warnings.join(" · "));
  show("alert", warnings.length > 0);
  const active = Object.keys(a.review_settings || {}).map(k => {
    const label = cameraLabels[names.indexOf(k)];
    const hz = a.review_hz?.[k];
    return hz == null ? label : label + " " + hz + "/" + a.review_settings[k].hz + " Hz";
  });
  $("loadModel").disabled = live("model");
  $("unloadModel").disabled = !live("model");
  $("model").disabled = Boolean(live("model") && val("endpoint").trim() === localEndpoint);
  modelInfo();
  set("render", busy && a.review ? "已开启 " + active.join("、") : "五路观察相机已关闭 · 三路机器人相机独立运行");
  const frames = a.frames || 0;
  const duration = a.recording ? " · " + (frames / (a.target_fps || 30)).toFixed(1) + " 秒有效轨迹" : "";
  const hold = a.recording && a.state === "holding" ? "已保持，按住肩键继续录制" :
    a.state === "recording" ? "正在录制 " + (a.device || "") : a.message;
  set("recordState", busy ? [frames + " 帧" + duration, hold, ...a.events || [], ...a.saved || []].join("   ") : "等待手柄示教任务");
  set("joints", busy && a.joints ? a.joints.map(v => v.toFixed(3)).join("   ") : "");
  const armStatus = ["left", "right"].map((side, i) => {
    const pad = s.controllers?.devices?.find(p => p.slot === side || (p.slot === "single" && p.side === i));
    const arm = i ? "右臂" : "左臂";
    if (!pad) return arm + "未绑定";
    const gap = a.joints?.[i * 7 + 6];
    const state = !pad.ready ? pad.pending || "待校准" : pad.enabled ? "使能键已按下" : pad.grip ? "仅按扳机，未使能" : "保持";
    const axis = pad.kind?.startsWith("joy") ? (pad.z_mode ? " · Z 升降" : " · XY 平移") : "";
    return arm + " " + state + axis + (Number.isFinite(gap) ? " · 夹爪 " + Math.round(gap * 1000) + " mm" : "");
  });
  set("armState", armStatus.join("　｜　"));
  const kinds = new Set((s.controllers?.devices || []).filter(p => p.slot).map(p => p.kind));
  const hints = [];
  if (kinds.has("joyL") || kinds.has("joyR")) hints.push("Joy-Con 按住 L / R 使能，短按摇杆切换 XY 和 Z，长按归零。Z 模式前推上升、后拉下降。ZL / ZR 闭合夹爪。");
  if (kinds.has("xbox") || kinds.has("g7")) hints.push("Xbox / G7 Pro 按住 LB 使能，左摇杆平移，右摇杆上下升降，RT 控制开合。单柄模式松开 LB 后按 Y 切臂。");
  if (kinds.has("xbox")) hints.push("Xbox 用十字键和右摇杆左右控制姿态。");
  if (kinds.has("g7")) hints.push("G7 Pro 用转腕控制姿态，按右摇杆归零。");
  set("controlsHint", hints.length ? hints.join(" ") + " 松开使能保持，断连恢复后点继续再使能。" : "请先在手柄页选择设备并绑定机械臂。");
  if (current === "pads") devices();
  if (current === "ppo") chart();
  displayMedia();
  document.querySelector(".launch").disabled = busy;
  for (const b of document.querySelectorAll("[data-act]")) {
    const op = b.dataset.act;
    b.disabled = !busy || (["save", "discard"].includes(op) && a.state !== "ended") || (op === "end" && !a.recording) || (["reset", "record"].includes(op) && a.recording);
  }
}

function connect() {
  const ws = new WebSocket("ws://" + location.host + "/ws");
  ws.onopen = () => {
    set("online", "● 工作站在线");
    retries = 0
  };
  ws.onmessage = e => {
    s = JSON.parse(e.data);
    update()
  };
  ws.onclose = () => {
    s = {};
    update();
    set("online", "○ 正在重连");
    setTimeout(connect, CobotCameraSyncUI.retryDelay("offline", retries++))
  }
}

function overlay() {
  let a = $("a"),
    b = $("b"),
    el = $("overlay"),
    c = el.getContext("2d");
  if (!a.naturalWidth || !b.naturalWidth) return;
  if (Math.abs(a.naturalWidth / a.naturalHeight - b.naturalWidth / b.naturalHeight) > .001) {
    c.clearRect(0, 0, el.width, el.height);
    notice("宽高比不一致，无法直接叠加");
    return
  }
  el.width = b.naturalWidth;
  el.height = b.naturalHeight;
  c.drawImage(a, 0, 0, el.width, el.height);
  c.globalAlpha = +val("opacity") / 100;
  c.drawImage(b, 0, 0);
}

function frame() {
  $("b").src = "/api/frame?path=" + encodeURIComponent(val("caldata")) + "&camera=" + val("cam") + "&index=" + val("idx")
}
for (const [input, img] of [
    ["actual", "a"],
    ["simulated", "b"]
  ]) {
  $(input).onchange = () => {
    if ($(input).files[0]) $(img).src = URL.createObjectURL($(input).files[0])
  };
  $(img).onload = overlay;
  $(img).onerror = () => notice("图像读取失败，请检查帧号")
}
$("opacity").oninput = overlay;
for (const b of document.querySelectorAll("[data-page]")) b.onclick = () => page(b.dataset.page);
for (const b of document.querySelectorAll("[data-act]")) b.onclick = () => act(b.dataset.act);
$("mode").onchange = () => mode();
$("showPlacementReport").onclick = () => page("files", s.jobs.sim.log.replace(/sim\.log$/, "summary.json"));
$("view").onchange = displayMedia;
$("model").onchange = () => {
  set("modelInfo", JSON.stringify(files.models[val("model")], null, 2));
  modelInfo();
};
$("useModelPrompt").onclick = () => {
  const prompt = files.models?.[val("model")]?.prompt;
  if (!prompt) return notice("该模型未登记默认指令");
  $("prompt").value = prompt;
};
$("useScenePrompt").onclick = () => {
  $("prompt").value = selectedScene().prompt;
  saveWebPrompt();
};
$("layout").onchange = () => {
  $("prompt").value = webPrompt();
  set("placementHelp", selectedScene().help);
  modelInfo();
};
$("reports").onchange = async () => {
  const path = val("reports");
  show("placementReport", false);
  set("report", "正在读取报告…");
  let text = "";
  if (path) {
    try {
      const response = await fetch(resource(path));
      text = response.ok ? await response.text() : "报告已移动或删除，请刷新资源";
    } catch { text = "无法读取报告，请刷新资源" }
  }
  if (path !== val("reports")) return;
  set("report", text.slice(0, 16000));
  if (!text.includes('"center_success_rate"')) return;
  let stats;
  try { stats = JSON.parse(text) } catch { return }
  if (!Array.isArray(stats.episodes) || !stats.attempts) return;
  const lines = ["每轮上限 " + stats.policy_seconds + " 秒 · 共 " + stats.attempts + " 轮",
    "中心落入  " + placementRate(stats, "center"), "完全落入  " + placementRate(stats, "full")];
  const seconds = value => value == null ? "—" : value.toFixed(2) + " 秒";
  for (const row of stats.episodes) lines.push("种子 " + row.seed + " · 中心 " +
    seconds(row.center_success_s) + " · 完全 " + seconds(row.full_success_s) + " · " + row.result);
  set("placementReport", lines.join("\n"));
  show("placementReport", true);
};
const names = ["cam_high", "cam_left_wrist", "cam_right_wrist", "cam_topdown", "cam_overview", "cam_front_left", "cam_front_right", "cam_side"];
const cameraLabels = ["中臂高位", "左腕", "右腕", "顶部", "全景", "左斜视", "右斜视", "低侧视"];
names.forEach((k, i) => {
  $("view").append(new Option(cameraLabels[i], k));
  if (i < 3) return;
  const row = document.createElement("div");
  row.className = "row";
  row.innerHTML = `<label><input type="checkbox" id="${k}On" checked>${cameraLabels[i]}</label>
    <select id="${k}Width" aria-label="${cameraLabels[i]}分辨率"><option value="320">320 × 240</option><option value="640">640 × 480</option></select>
    <label><input type="number" min="1" max="15" id="${k}Hz" value="5"> FPS</label>
    <label><input type="checkbox" id="${k}Record">录像</label>`;
  $("reviewOptions").append(row);
});
opts("cam", names.slice(0, 3));
setInterval(async () => {
  const l = $("output");
  let v = await (await fetch("/api/log/" + val("log"))).json();
  if (l.textContent !== v) {
    l.textContent = v || "等待日志";
    l.scrollTop = l.scrollHeight
  }
}, 1600);
page(sections.includes(location.hash.slice(1)) ? location.hash.slice(1) : "run");
if (current !== "files" && current !== "cal") refresh();
connect()
