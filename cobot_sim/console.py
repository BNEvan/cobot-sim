"""Local Cobot simulation console. Run from the project root with the Isaac interpreter."""

import asyncio
import fcntl
import os
import signal
import subprocess
import sys
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import gamesir, ipc
from .cameras import REVIEW_CAMERAS
from .launch import default_model, registry
from .policy import CAMERAS, CUBE_PROMPT, Policy, policy_context
from .preview import gpu
from .placement import POLICY_SECONDS
from .workbench import workbench_args
from .robot_files import default_usd

RUNS = Path("runs")
WEB = Path(__file__).with_name("web")
PY = sys.executable
OPENPI = Path("build/migration/runtime/openpi")
MODEL_PY = "build/openpi-mirror/bin/python"
if not Path(MODEL_PY).is_file():
    MODEL_PY = str(OPENPI / ".venv/bin/python")
CLIENT = OPENPI / "packages/openpi-client/src"
CLIENT_PATHS = ("build/client-deps", CLIENT, "build/migration/deployment/pi05/common/runtime_lib")
LOCAL_POLICY = "ws://127.0.0.1:8000"
sys.path.extend(str(Path(p).resolve()) for p in CLIENT_PATHS)
MEDIA = ("three", "six", *CAMERAS, *REVIEW_CAMERAS)
jobs = {}
GPU = {}
channel = ""
model_id = ""


def path_in_runs(path, ext):
    p = Path(path).resolve()
    if not p.is_relative_to(RUNS.resolve()) or not p.is_file() or p.suffix not in ext:
        raise HTTPException(400, "文件不存在或不在 runs 目录内")
    return p


def running(name):
    return name in jobs and jobs[name][0].poll() is None


def spawn(name, cmd, out):
    if running(name):
        raise HTTPException(409, "任务已运行")
    out.mkdir(parents=True, exist_ok=True)
    log = out / (name + ".log")
    paths = CLIENT_PATHS
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if cmd[0] == MODEL_PY:
        paths = (OPENPI / "src", CLIENT)
        env.update(JAX_PLATFORMS="cpu", HF_HUB_OFFLINE="1")
    env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in (".", *paths))
    with log.open("ab") as f:
        proc = subprocess.Popen(
            [str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
    jobs[name] = (proc, log)


def stop(name):
    if running(name):
        proc = jobs[name][0]
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if name != "rf":
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def clear_views():
    for name in MEDIA:
        for ext in ("jpg", "rgb"):
            (ipc.ROOT / f"{name}.{ext}").unlink(missing_ok=True)


async def watch():
    global GPU
    prev = False
    while True:
        GPU = await asyncio.to_thread(gpu)
        GPU["rf"] = [dict(path=d, pid=pid, access=os.access(d, os.R_OK | os.W_OK))
                     for pid in gamesir.PRODUCTS for d in gamesir.receiver(pid)]
        live = running("sim")
        if prev and not live:
            clear_views()
        prev = live
        if live and GPU.get("free", 99999) < 1024 and ipc.read(channel).get("review"):
            ipc.send(channel, op="review", on=False, width=320, hz=5, record=False)
        await asyncio.sleep(1.5)


@asynccontextmanager
async def lifespan(app):
    lock = (ipc.setup() / "console.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    clear_views()
    list(ipc.drain("pad"))
    folder = RUNS / "console"
    watcher = asyncio.create_task(watch())
    try:
        for name, module, opts in [("pads", "devices", ["--service"]), ("jpeg", "preview", [])]:
            spawn(name, [PY, "-m", "cobot_sim." + module, *opts], folder)
        yield
    finally:
        watcher.cancel()
        if running("sim"):
            ipc.send(channel, op="stop")
            for _ in range(50):
                if not running("sim"):
                    break
                await asyncio.sleep(0.1)
        for name in list(jobs)[::-1]:
            stop(name)
        lock.close()


app = FastAPI(lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.middleware("http")
async def local(request: Request, call_next):
    if request.method != "GET" and (
        request.headers.get("x-cobot") != "sim"
        or request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none")
    ):
        return Response(status_code=403)
    return await call_next(request)


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/files")
def files():
    items = {"episodes": [], "checkpoints": [], "videos": [], "optical": [], "images": [], "reports": []}
    for p in RUNS.rglob("*"):
        if not p.is_file() or p.name.startswith(".") or p.is_symlink():
            continue
        group = {
            ".hdf5": "episodes",
            ".mp4": "videos",
            ".pt": "checkpoints",
            ".jpg": "images",
            ".png": "images",
        }.get(p.suffix)
        if p.name == "optical.json":
            group = "optical"
        if p.name in ("summary.json", "evaluation.json", "validation.json") or p.name.endswith("-validation.json"):
            group = "reports"
        if group:
            items[group].append(str(p))
    return dict(**{k: sorted(v) for k, v in items.items()}, models=registry())


@app.get("/api/file")
def media(path: str):
    return FileResponse(path_in_runs(path, {".mp4", ".png", ".jpg", ".json", ".hdf5"}))


@app.get("/api/teaching")
def teaching_report(path: str):
    from tools.check_teaching import check

    source = path_in_runs(path, {".hdf5"})
    try:
        return check(source)
    except KeyError as exc:
        raise HTTPException(422, "缺少示教字段，请选择手柄录制的原始 HDF5 文件") from exc
    except (ValueError, OSError, IndexError) as exc:
        raise HTTPException(422, f"无法检验示教轨迹 · {exc}") from exc


@app.get("/api/poster")
def poster(path: str):
    import cv2

    video = cv2.VideoCapture(str(path_in_runs(path, {".mp4"})))
    try:
        ok, img = video.read()
        if not ok:
            raise HTTPException(404)
        return Response(cv2.imencode(".jpg", img)[1].tobytes(), media_type="image/jpeg")
    finally:
        video.release()


@app.get("/api/frame")
def frame(path: str, camera: str, index: int = 0):
    import cv2
    import h5py

    if camera not in CAMERAS:
        raise HTTPException(400, "相机名无效")
    with h5py.File(path_in_runs(path, {".hdf5"})) as f:
        data = f["observations/images/" + camera]
        if not 0 <= index < len(data):
            raise HTTPException(400, "帧号超出范围")
        return Response(cv2.imencode(".jpg", data[index][:, :, ::-1])[1].tobytes(), media_type="image/jpeg")


@app.get("/api/view/{name}")
async def view(name: str):
    if name not in MEDIA:
        raise HTTPException(404)

    async def stream():
        last = 0
        p = ipc.ROOT / (name + ".jpg")
        while True:
            try:
                m = p.stat().st_mtime_ns
                if m != last:
                    data = p.read_bytes()
                    # Finish each part immediately. When the simulation is on
                    # hold there might never be a second frame to delimit it.
                    prefix = b"--frame\r\n" if not last else b""
                    header = f"Content-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n".encode()
                    last = m
                    yield prefix + header + data + b"\r\n--frame\r\n"
            except FileNotFoundError:
                pass
            await asyncio.sleep(0.065)

    return StreamingResponse(
        stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def snapshot():
    pads = ipc.read("pads")
    return dict(
        gpu=GPU,
        controllers=pads if ipc.fresh(pads, 0.5) else {},
        model=model_id,
        jobs={k: {"code": p.poll(), "log": str(l)} for k, (p, l) in jobs.copy().items()},
        sim=ipc.read(channel) if channel else {},
        available=[k for k in MEDIA if (ipc.ROOT / (k + ".jpg")).exists()],
    )


@app.websocket("/ws")
async def websocket(ws: WebSocket):
    if urlparse(ws.headers.get("origin", "")).netloc != ws.headers.get("host"):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        while True:
            await ws.send_json(snapshot())
            await asyncio.sleep(0.1)
    except (WebSocketDisconnect, OSError):
        pass


@app.get("/api/log/{name}")
def logs(name: str):
    if name not in jobs:
        return ""
    with jobs[name][1].open("rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - 6500))
        return f.read().decode("utf8", "replace")


@app.post("/api/pad")
async def pad(cmd: dict):
    if (
        not isinstance(cmd.get("id"), str)
        or cmd.get("op") not in ("settings", "bind", "center", "range", "bias", "zero")
        or "id" not in cmd
    ):
        raise HTTPException(400, "手柄命令无效")
    ipc.send("pad", **cmd)
    return {"ok": True}


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["gamepad", "keyboard", "script", "replay", "policy", "train", "evaluate"]
    device: Literal["cpu", "cuda:0"] = "cpu"
    layout: Literal["auto", "original", "center-left"] = "auto"
    seed: int | None = Field(None, ge=0, le=2147483647)
    episodes: int = Field(1, ge=1, le=10000)
    gui: bool = False
    randomized: bool = False
    videos: bool = False
    replay: str = ""
    optical: str = ""
    endpoint: str = LOCAL_POLICY
    prompt: str = ""
    rtc: bool = False
    steps: int = Field(10, ge=1, le=50)
    policy_seconds: int = Field(POLICY_SECONDS, ge=1, strict=True)
    horizon: int = Field(25, ge=1, le=49)
    checkpoint: str = ""
    iterations: int = Field(100, gt=0)
    envs: int = Field(12, ge=1, le=2048)
    lr: float | None = Field(None, gt=0, lt=1)
    compact: bool = True
    pregrasp: bool = False
    warmstart: bool = False
    fixed_lr: bool = False
    observe: int = Field(-1, ge=-1)

    def command(self, ident, out):
        ppo = self.mode in ("train", "evaluate")
        cmd = [PY, "-m", "cobot_sim.ppo" if ppo else "cobot_sim.rollout"]
        if not ppo:
            cmd.append("teleop" if self.mode in ("gamepad", "keyboard") else self.mode)
        cmd.extend(
            ["--usd", default_usd(), "--output", out, "--device", self.device, "--channel", ident]
        )
        if self.seed is not None:
            cmd.extend(["--seed", self.seed])
        if self.gui or self.mode == "keyboard":
            cmd.append("--gui")
        if self.randomized:
            cmd.append("--randomized")
        if ppo:
            if self.mode == "evaluate" and not self.checkpoint:
                raise HTTPException(400, "评测需要 checkpoint")
            if self.warmstart and self.checkpoint:
                raise HTTPException(400, "热启动不能同时加载 checkpoint")
            cmd.extend(["--num-envs", self.envs, "--iterations", self.iterations, "--observe", self.observe])
            for flag, on in [
                ("--evaluate", self.mode == "evaluate"),
                ("--compact-observations", self.compact),
                ("--pregrasp", self.pregrasp),
                ("--warmstart", self.warmstart),
                ("--fixed-learning-rate", self.fixed_lr),
            ]:
                if on:
                    cmd.append(flag)
            if self.lr:
                cmd.extend(["--learning-rate", self.lr])
            if self.checkpoint:
                cmd.extend(["--checkpoint", path_in_runs(self.checkpoint, {".pt"})])
        else:
            cmd.extend([*workbench_args(), "--episodes", self.episodes])
            if self.mode == "gamepad":
                cmd.extend(["--input", "gamepad"])
            if self.layout != "auto":
                cmd.extend(["--layout", self.layout])
            if self.videos:
                cmd.append("--videos")
            if self.optical:
                cmd.extend(["--optical", path_in_runs(self.optical, {".json"})])
            if self.mode == "replay":
                cmd.extend(["--replay", path_in_runs(self.replay, {".hdf5"})])
            if self.mode == "policy":
                if urlparse(self.endpoint).scheme not in ("ws", "wss"):
                    raise HTTPException(400, "需要 ws:// 或 wss:// 策略地址")
                local = (
                    model_id if running("model") and self.endpoint == LOCAL_POLICY else "external"
                )
                cmd.extend(["--prompt", policy_context(local, self.prompt)["prompt"]])
                cmd.extend(["--endpoint", self.endpoint, "--model-id", local, "--execute-steps", self.steps])
                cmd.extend(["--policy-seconds", self.policy_seconds])
                if self.rtc:
                    cmd.extend(["--rtc", "--rtc-horizon", self.horizon])
            elif self.mode != "replay":
                cmd.extend(["--prompt", self.prompt.strip() or CUBE_PROMPT])
        return list(map(str, cmd))


@app.post("/api/start")
async def start(job: Start):
    global channel
    if running("sim"):
        raise HTTPException(409, "请先停止当前任务")
    ident = "sim-" + uuid4().hex
    out = RUNS / "console" / ident
    cmd = job.command(ident, out)
    if job.mode == "policy":
        await asyncio.to_thread(check_policy, job.endpoint)
        if running("sim"):
            raise HTTPException(409, "检查模型期间已有其他任务启动")
    if GPU.get("error"):
        raise HTTPException(409, GPU["error"])
    if job.mode == "gamepad":
        pads = ipc.read("pads")
        bound = [p for p in pads.get("devices", []) if p["slot"]]
        if not ipc.fresh(pads):
            raise HTTPException(409, "手柄服务没有及时更新，请检查输入服务")
        if not bound:
            raise HTTPException(409, "尚未绑定手柄，请在手柄页选择左臂、右臂或单柄切臂，再点绑定")
        labels = {"left": "左臂", "right": "右臂", "single": "单柄"}
        issues = [
            f"{labels[p['slot']]} · {p.get('pending') or p.get('note') or '请检查校准'}"
            for p in bound if not p["ready"]
        ]
        if issues:
            raise HTTPException(409, "，".join(issues))
    clear_views()
    spawn("sim", cmd, out)
    channel = ident
    if "--prompt" in cmd:
        job = job.model_copy(update={"prompt": cmd[cmd.index("--prompt") + 1]})
    (out / "settings.json").write_text(job.model_dump_json(indent=2))
    return {"run": ident}


class CameraOption(BaseModel):
    width: Literal[320, 640] = 320
    hz: int = Field(5, ge=1, le=15)
    record: bool = False


class Action(BaseModel):
    op: Literal[
        "stop",
        "pause",
        "resume",
        "record",
        "end",
        "save",
        "discard",
        "reset",
        "review",
        "rf",
        "model",
        "export",
        "video",
    ]
    on: bool = False
    cameras: dict[str, CameraOption] | None = None
    width: Literal[320, 640] = 320
    hz: int = Field(5, ge=1, le=15)
    record: bool = False
    model: str = Field(default_factory=default_model)
    prompt: str = ""
    episode: str = ""


@app.post("/api/action")
async def action(a: Action):
    global model_id
    folder = RUNS / "console"
    if a.op in ("rf", "model"):
        if not a.on:
            stop(a.op)
        elif a.op == "rf":
            available = [d["pid"] for d in GPU.get("rf", []) if d["access"]]
            if len(available) != 1 or available[0] not in gamesir.PRODUCTS:
                raise HTTPException(409, "请仅授权一只 G7 Pro（10a8 无线或 10a7 有线），详见 README")
            spawn("rf", [PY, "-m", "cobot_sim.gamesir", "--claim-" + available[0]], folder)
        else:
            if a.model not in registry():
                raise HTTPException(400, "模型未登记")
            if running("sim") and ipc.read(channel).get("review"):
                raise HTTPException(409, "请先关闭五路观察相机")
            if GPU.get("error"):
                raise HTTPException(409, GPU["error"])
            spawn(
                "model",
                [
                    PY,
                    "-m",
                    "cobot_sim.launch",
                    "--python",
                    MODEL_PY,
                    "--model",
                    a.model,
                    "--prompt",
                    a.prompt.strip() or CUBE_PROMPT,
                ],
                folder,
            )
            model_id = a.model
    elif a.op in ("export", "video"):
        path = path_in_runs(a.episode, {".hdf5"})
        if a.op == "export" and a.model not in registry():
            raise HTTPException(400, "模型未登记")
        uid = str(time.time_ns())
        cmd = (
            [MODEL_PY, "-m", "cobot_sim.export", path, "--repo-id", "local/cobot_" + uid, "--model", a.model]
            if a.op == "export"
            else [PY, "-m", "cobot_sim.video", path, path.parent / ("video_" + uid)]
        )
        spawn("data", cmd, folder)
    else:
        if not running("sim"):
            raise HTTPException(409, "任务未运行")
        if a.op == "review" and a.on:
            if a.cameras is not None and (not a.cameras or set(a.cameras) - set(REVIEW_CAMERAS)):
                raise HTTPException(400, "请至少选择一路有效的观察相机")
            if GPU.get("free", 0) < 1536:
                raise HTTPException(409, "开启观察相机需至少 1536 MiB 可用显存")
        ipc.send(channel, **a.model_dump())
    return {"ok": True}


def check_policy(endpoint):
    try:
        with closing(Policy(endpoint, 4)) as p:
            return {"ready": True, "version": p.metadata["rtc_protocol_version"]}
    except (ConnectionRefusedError, TimeoutError) as exc:
        if endpoint == LOCAL_POLICY:
            if running("model"):
                msg = "本地模型正在启动，请等待 RTC 握手成功"
            elif "model" in jobs and jobs["model"][0].poll():
                msg = "本地模型已退出，请查看模型日志并重新加载"
            else:
                msg = "本地 OpenPI 未连接，请先点「加载模型」或填写正在运行的服务地址"
        else:
            msg = "无法连接所填的 OpenPI 地址，请核对主机、端口和服务状态"
        raise HTTPException(409, msg) from exc
    except Exception as exc:
        raise HTTPException(409, f"OpenPI RTC v1 握手失败，{exc}") from exc


class Probe(BaseModel):
    endpoint: str = LOCAL_POLICY


@app.post("/api/probe")
def probe(request: Probe = Probe()):
    return check_policy(request.endpoint)


app.mount("/web", StaticFiles(directory=WEB), name="web")
if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8016)
    try:
        uvicorn.run(app, access_log=False, host="127.0.0.1", port=parser.parse_args().port,
                    timeout_graceful_shutdown=3)
    except KeyboardInterrupt:
        # Uvicorn re-raises SIGINT after completing the lifespan shutdown.
        print("Cobot 控制台已退出。")
