# Cobot Sim

在 Isaac Sim 和 Isaac Lab 中运行 Cobot Magic 双臂抓放任务。默认抓取方块，也可选择[土豆与浅盘](docs/usage.md#土豆与浅盘)或[小黄鸭与蓝杯](docs/usage.md#小黄鸭与蓝杯)布局。可以从脚本演示开始，再通过本地网页控制台进行手柄示教、三路相机录制、HDF5 回放和 PPO 训练。

底盘、后方示教臂和中间相机臂固定。两只前臂按先左后右接收 14 维指令，每侧包含 6 个关节角（弧度）和 1 个夹爪开度（米）。基础仿真无需 ROS 2、真机、模型权重或 `real2sim_trans/`。

**仓库已包含[基础模型](assets/robot/README.md)**，包括 [URDF](assets/robot/cobot.urdf)、28 个网格和 [Isaac Sim USD](assets/robot/cobot.usd)，合计约 224 MiB。普通 Git 克隆即可获取，无需 Git LFS。环境就绪后可直接启动，不需要另外下载厂家模型或进行 URDF 转换。

[手柄与录制](docs/usage.md#本机仿真控制台与手柄示教) · [OpenPI](docs/usage.md#openpi-与-rtc) · [训练与回放](docs/usage.md#方块任务与-ppo)

## 项目目录

| 路径 | 内容 |
| --- | --- |
| `cobot_sim/` | 仿真、采集、策略和控制台代码，网页位于 `web/` |
| `assets/` | `robot/` 存放机器人模型，`tabletop/` 存放桌面物体 |
| `tools/`、`tests/`、`docs/` | 检查与导出工具、单元测试、使用指南 |
| `runs/` | 按项目和批次保存实验。方块实验位于 `cube/<批次>/`，网页任务位于 `console/`，小黄鸭示教位于 `duck_cup_pi05/` |
| `build/datasets/local/` | 正式导出的 LeRobot 数据集。旁边的 `.hf/datasets/` 存放读取 Parquet 时生成的缓存 |
| `build/diagnostics/` | 诊断录制、报告和试验脚本 |
| `real2sim_trans/`、`build/migration/` | 工作站原始迁移包与解包后的运行资源 |

相机外参使用仿真默认挂点。录像整理和从 HDF5 重新导出 MP4 的方法见[使用指南](docs/usage.md#按项目目录浏览数据与回放)。

## 1. 准备环境

以下命令适用于 Linux x86-64 和 Bash。本项目验证环境为 Ubuntu 24.04、Python 3.12、Isaac Sim 6.2.0、Isaac Lab v3.0.0、PyTorch 2.11.0（CUDA 13.0）和 RTX 5080。需要能运行 Isaac Sim 的 NVIDIA 驱动及 RTX 显卡。即使物理仿真选择 CPU，三路相机仍使用 GPU。

先确认 `nvidia-smi -L` 能列出显卡。下列命令克隆项目，后续命令均在仓库根目录执行。

```bash
git clone https://github.com/BNEvan/cobot-sim.git
cd cobot-sim
```

### 新建环境

先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，再运行下列命令。安装脚本会校验机器人文件、创建项目内的 `.venv`、下载 Isaac Sim、PyTorch 和 [Isaac Lab v3.0.0](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/isaaclab/installation.rst)，最后安装项目依赖并检查 CUDA。首次安装需要联网，使用 Isaac Sim 时请按提示阅读并接受 NVIDIA 的许可条款。安装后请保留 `build/IsaacLab` 源码目录。

```bash
sudo apt update
sudo apt install -y git curl build-essential linux-libc-dev libusb-1.0-0
./setup.sh
export ISAAC_PY="$PWD/.venv/bin/python"
```

### 已有 Isaac 环境

如果已安装兼容版本的 Isaac Sim、Isaac Lab 和 PyTorch，跳过上面的新建环境步骤。将第一行改为已有解释器的绝对路径。也可用 `"$ISAAC_PY" -m pip install -r requirements.txt` 替代 uv 安装项目依赖。

```bash
export ISAAC_PY="/path/to/isaac-env/bin/python"
uv pip install --python "$ISAAC_PY" -r requirements.txt
./setup.sh --check
```

`--check` 只检查模型、依赖和显卡，不安装软件。每次新开终端用命令行运行仿真前需重新设置 `ISAAC_PY`。使用项目内的 `.venv` 时，`./start.sh` 会自动找到它。如需导出 MP4、自动打开浏览器或使用临时手柄授权，可另装 `sudo apt install ffmpeg xdg-utils acl`。

## 2. 运行一轮方块抓放

```bash
"$ISAAC_PY" -m cobot_sim.rollout script --episodes 1 --output runs/smoke
```

此命令在无窗口模式下抓取方块并放入绿色目标区。首次启动需等待着色器编译。成功时 `runs/smoke/summary.json` 的 `episodes[0].result` 为 `placed`。录制文件 `runs/smoke/episode_1000.hdf5` 包含三路 RGB、关节状态、实际动作和时间戳。仅使用网页时可以直接跳到下一节。

控制台、脚本任务、PPO 和诊断工具默认使用 `assets/robot/`。工作站同时存在 `build/cobot.urdf` 和 `build/usd/cobot.usd` 时优先使用本地模型。可用 `--usd assets/robot/cobot.usd` 显式选择随仓库提供的模型。自定义机器人执行脚本或手柄任务时，请同时传入对应的 `--urdf`。

## 3. 打开控制台

```bash
./start.sh
# 无桌面环境可改用以下命令
# ./start.sh --no-browser
```

打开 [http://127.0.0.1:8016/](http://127.0.0.1:8016/)，选择任务并点击「启动任务」。在「数据与回放」可以选择刚刚生成的 HDF5。关闭网页后服务仍会运行，请先保存示教，再在启动终端按 **Ctrl+C** 退出。端口占用时可用 `COBOT_PORT=8020 ./start.sh`。

远程使用时，在自己电脑上执行 `ssh -N -L 8016:127.0.0.1:8016 用户名@工作站`，再打开同一地址。隧道可控制工作站上的任务，请仅向可信用户开放。

## 从上游重新构建（可选）

只有修改机器人结构、应用迁移包姿态或重新生成 USD 时才需要本节。**这些命令会写入本地构建目录**，不会改动仓库自带模型。

```bash
"$ISAAC_PY" -m cobot_sim.prepare upstream
"$ISAAC_PY" -m cobot_sim.assets --upstream build/upstream
"$ISAAC_PY" -m cobot_sim.isaac import
```

第一步从 [AgileX 的固定版本](https://github.com/agilexrobotics/mobile_aloha_sim/tree/f799ae0192c0c2bbd502ec4d9bbec8c2633acd1a) 获取厂家原始 URDF 和 32 个网格，约 206 MiB。查看 `build/cobot.json` 中的 `pose_source` 和 `result.active_joints`，应分别为 `nominal` 或 `migration`、16。导入成功时 `runs/asset/import.json` 中的 `status` 为 `passed`。

## 可选的工作站资料

仓库不分发迁移归档、实测数据、模型权重或重建场景。基础模式使用对称的固定臂姿态、近似针孔相机和带碰撞的简单桌面，适合验证仿真流程。需要复现实物时，请使用自己有权使用的资料，并核对相机外参。

| 功能 | 放入项目根目录下 `real2sim_trans/` 的文件 | 后续操作 |
| --- | --- | --- |
| 迁移包中的固定臂姿态和相机内参 | `task2-sources.tar.gz` 与 `task2-supplement.tar.gz` | 保留两个原始归档，按上节重新构建 URDF 和 USD |
| 重建工作台 | `cobot-appearance-v2(1).usdz` | 执行 `"$ISAAC_PY" -m cobot_sim.workbench`，保留原 USDZ。控制台自动使用生成的 `build/workbench.usda` |
| OpenPI RTC 客户端和样例 | 两个 Task2 归档 | 见[客户端配置](docs/usage.md#openpi-与-rtc)，远程推理也需要协议代码 |
| 本地示例模型 | 两个 Task2 归档及 `checkpoint-step_2000.tar` | 另建 Python 3.11 模型环境，见[本地推理](docs/usage.md#openpi-与-rtc) |

只放入一个姿态归档会触发缺文件错误。要恢复基础模式，请将两个归档和生成的 `build/workbench.usda` 移出对应目录，再重建 URDF 与 USD。命令行任务仅在显式传入 `--workbench build/workbench.usda` 时使用重建桌面。

## 测试和排错

```bash
"$ISAAC_PY" -m unittest discover -s tests -v
"$ISAAC_PY" -m cobot_sim.isaac probe
```

- 单元测试默认跳过 OpenPI 回环测试。仓库自带 URDF 可直接运行逆运动学和相机取景测试。
- GPU 探针独立检查物理和三路渲染，结果写入 `runs/stage0/probe.json`。若失败，先在运行仿真的同一终端检查 `nvidia-smi -L` 和 PyTorch 的 CUDA 状态。
- 找不到模块时，确认当前目录包含 `cobot_sim/`，并检查 `"$ISAAC_PY" -c 'import sys; print(sys.executable)'`。仅安装 `requirements.txt` 无法提供 Isaac Sim 或 Isaac Lab。
- 控制台任务失败时，先看 `runs/console/sim-*/sim.log`。显存不足可关闭观察相机、原生窗口或本地模型。
- `build/` 保存下载的资产、构建产物及可选环境，`runs/` 保存录制、训练结果和手柄配置。两者都被 Git 忽略。清理磁盘前请备份需要保留的实验数据。
