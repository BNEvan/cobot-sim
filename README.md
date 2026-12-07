# Cobot Sim

在 Isaac Sim 和 Isaac Lab 中运行 Cobot Magic 双臂方块抓放任务。可以从脚本演示开始，再通过本地网页控制台进行手柄示教、三路相机录制、HDF5 回放和 PPO 训练。

底盘、后方示教臂和中间相机臂固定。两只前臂按先左后右接收 14 维指令，每侧包含 6 个关节角（弧度）和 1 个夹爪开度（米）。基础仿真无需 ROS 2、真机、模型权重或 `real2sim_trans/`。

[手柄与录制](docs/usage.md#本机仿真控制台与手柄示教) · [相机标定](docs/usage.md#apriltag-离线标定) · [OpenPI](docs/usage.md#openpi-与-rtc) · [训练与回放](docs/usage.md#方块任务与-ppo)

## 1. 准备环境

以下命令适用于 Linux x86-64 和 Bash。本项目验证环境为 Ubuntu 24.04、Python 3.12、Isaac Sim 6.2.0、Isaac Lab v3.0.0、PyTorch 2.11.0（CUDA 13.0）和 RTX 5080。需要能运行 Isaac Sim 的 NVIDIA 驱动及 RTX 显卡。即使物理仿真选择 CPU，三路相机仍使用 GPU。

先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，确认 `nvidia-smi -L` 能列出显卡。首次安装会下载大型依赖并要求接受 NVIDIA 的使用条款。已有兼容环境可直接跳到下面的项目依赖步骤。

```bash
sudo apt update
sudo apt install -y git curl build-essential linux-libc-dev libusb-1.0-0
git clone https://github.com/BNEvan/cobot-sim.git
cd cobot-sim
nvidia-smi -L
```

在项目根目录创建独立环境。Isaac Lab 源码保留在 `build/IsaacLab`，安装后仍需保留该目录。安装细节见 [Isaac Lab v3.0.0 安装说明](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/isaaclab/installation.rst)。

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install "isaacsim[all,extscache]==6.2.0.0" \
  --extra-index-url https://pypi.nvidia.com \
  --index-strategy unsafe-best-match --prerelease=allow
uv pip install -U torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu130
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git build/IsaacLab
(cd build/IsaacLab && ./isaaclab.sh -i)
```

安装项目依赖。若复用现有环境，把第一行改为该环境 Python 的绝对路径。**每次新开终端都在项目根目录重新设置 `ISAAC_PY`**。下文的所有 Python 命令均从这里运行。

```bash
export ISAAC_PY="$PWD/.venv/bin/python"
uv pip install --python "$ISAAC_PY" -r requirements.txt
"$ISAAC_PY" -c 'import cv2, evdev, fastapi, h5py, numpy, scipy, torch, yaml; print(torch.__version__, torch.cuda.is_available())'
```

输出最后一项应为 `True`。如需导出 MP4、自动打开浏览器或使用临时手柄授权，可另装 `sudo apt install ffmpeg xdg-utils acl`。

## 2. 构建机器人并运行一轮

```bash
"$ISAAC_PY" -m cobot_sim.prepare upstream
"$ISAAC_PY" -m cobot_sim.assets --upstream build/upstream
"$ISAAC_PY" -m cobot_sim.isaac import
"$ISAAC_PY" -m cobot_sim.rollout script --usd build/usd/cobot.usd \
  --episodes 1 --output runs/smoke
```

第一步从 [AgileX 的固定版本](https://github.com/agilexrobotics/mobile_aloha_sim/tree/f799ae0192c0c2bbd502ec4d9bbec8c2633acd1a) 下载 URDF 和 32 个网格，约 206 MiB。下载中断可重跑，已有的非空文件会复用。随后生成机器人、导入 USD，并在无窗口模式下抓取方块，放入绿色目标区。首次启动需等待着色器编译。

| 检查位置 | 预期结果 |
| --- | --- |
| `build/cobot.json` | `result.active_joints` 为 16，未提供迁移包时 `pose_source` 为 `nominal` |
| `runs/asset/import.json` | `status` 为 `passed`，列出一个关节树根和三路相机 |
| `runs/smoke/summary.json` | 一轮成功时 `episodes[0].result` 为 `placed` |
| `runs/smoke/episode_1000.hdf5` | 包含三路 RGB、关节状态、实际动作和时间戳 |

## 3. 打开控制台

```bash
./start.sh
# 无桌面环境可改用以下命令
# ./start.sh --no-browser
```

打开 [http://127.0.0.1:8016/](http://127.0.0.1:8016/)，选择任务并点击「启动任务」。在「数据与回放」可以选择刚刚生成的 HDF5。关闭网页后服务仍会运行，请先保存示教，再在启动终端按 **Ctrl+C** 退出。端口占用时可用 `COBOT_PORT=8020 ./start.sh`。

远程使用时，在自己电脑上执行 `ssh -N -L 8016:127.0.0.1:8016 用户名@工作站`，再打开同一地址。隧道可控制工作站上的任务，请仅向可信用户开放。

## 可选的工作站资料

仓库不分发迁移归档、实测数据、模型权重或重建场景。基础模式使用对称的固定臂姿态、近似针孔相机和带碰撞的简单桌面，适合验证仿真流程。需要复现实物时，请使用自己有权使用的资料，并核对相机外参。

| 功能 | 放入项目根目录下 `real2sim_trans/` 的文件 | 后续操作 |
| --- | --- | --- |
| 迁移包中的固定臂姿态和相机内参 | `task2-sources.tar.gz` 与 `task2-supplement.tar.gz` | 保留两个原始归档，重跑第 2 节的 `assets` 和 `isaac import` |
| 重建工作台 | `cobot-appearance-v2(1).usdz` | 执行 `"$ISAAC_PY" -m cobot_sim.workbench`，保留原 USDZ。控制台自动使用生成的 `build/workbench.usda` |
| OpenPI RTC 客户端和样例 | 两个 Task2 归档 | 见[客户端配置](docs/usage.md#openpi-与-rtc)，远程推理也需要协议代码 |
| 本地示例模型 | 两个 Task2 归档及 `checkpoint-step_2000.tar` | 另建 Python 3.11 模型环境，见[本地推理](docs/usage.md#openpi-与-rtc) |

只放入一个姿态归档会触发缺文件错误。要恢复基础模式，请将两个归档和生成的 `build/workbench.usda` 移出对应目录，再重建 URDF 与 USD。命令行任务仅在显式传入 `--workbench build/workbench.usda` 时使用重建桌面。

## 测试和排错

```bash
"$ISAAC_PY" -m unittest discover -s tests -v
"$ISAAC_PY" -m cobot_sim.isaac probe
```

- 单元测试默认跳过 OpenPI 回环测试。未生成 URDF 时，依赖它的测试也会跳过。
- GPU 探针独立检查物理和三路渲染，结果写入 `runs/stage0/probe.json`。若失败，先在运行仿真的同一终端检查 `nvidia-smi -L` 和 PyTorch 的 CUDA 状态。
- 找不到模块时，确认当前目录包含 `cobot_sim/`，并检查 `"$ISAAC_PY" -c 'import sys; print(sys.executable)'`。仅安装 `requirements.txt` 无法提供 Isaac Sim 或 Isaac Lab。
- 控制台任务失败时，先看 `runs/console/sim-*/sim.log`。显存不足可关闭观察相机、原生窗口或本地模型。
- `build/` 保存下载的资产、构建产物及可选环境，`runs/` 保存录制、训练结果和手柄配置。两者都被 Git 忽略。清理磁盘前请备份需要保留的实验数据。
