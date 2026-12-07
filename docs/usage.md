# Cobot Sim 使用指南

先按 [README](../README.md) 完成环境安装和机器人构建。以下命令在仓库根目录运行，沿用已导出的 `ISAAC_PY`。

## 本机仿真控制台与手柄示教

### 快速启动和退出

在工作站终端运行以下命令。脚本会自动打开 [本机控制台](http://127.0.0.1:8016/)，使用 `./start.sh --no-browser` 可跳过打开浏览器。

```bash
./start.sh
```

保持终端打开，在网页选择任务并点击「启动任务」。需要本地 OpenPI 推理时，先在「模型部署」加载模型。手柄校准、录像浏览和离线标定可以独立运行，无需预先启动 Isaac Sim。

结束时先保存需要保留的示教，在启动终端按一次 **Ctrl+C**，等待返回命令行。控制台会停止仿真和自己启动的模型、手柄及预览进程，释放已接管的 G7 接口。关闭网页不会停止服务。

如果之前通过 `systemd-run` 启动了本项目的 `cobot-console-session.service`，脚本会复用这个后台会话，Ctrl+C 也会关闭它。若其他终端已直接启动控制台，请回原终端退出。

### 手动检查与启动

服务仅监听本机。启动仿真前请确认 `nvidia-smi -L` 正常，且已按 README 生成机器人 USD。需要单独检测手柄或调试控制台时，可在项目根目录运行以下命令。

```bash
"$ISAAC_PY" -m cobot_sim.devices --seconds 3
"$ISAAC_PY" -m cobot_sim.console --port 8016
```

1. **连接**。在 Linux 中连接手柄。在「手柄与校准」展开节点列表，检查每只手柄的标识、按键、轴范围和权限。Joy-Con 的按键和 IMU 分开授权。G7 Pro 可以用有线或 2.4 GHz 接收器。已配置自动授权时，直接点「连接 G7 Pro 六轴」并确认采样率。结束时点「释放 G7 Pro 接口」。只有使用临时授权时才需要另外撤销权限。兼容模式的摇杆输入无法完成六轴校准。
2. **校准**。松开摇杆和扳机采中心，摇杆转满一圈，模拟扳机分别压到底再松开，保存满行程。Joy-Con 另按 ZL/ZR，检查开度在 0 和 100% 间切换。带 IMU 的手柄平放静置 5 秒后，自然握持归零并核对姿态图。量程、死区、映射和灵敏度按标识保存在 `runs/controllers`。重连后重新核对绑定、静止零偏及握持参考。无序列号的同型号手柄请保持 USB 端口固定。
3. **绑定与练习**。选择左臂、右臂或单柄切臂，点击绑定。「人工示教」中选择是否打开原生窗口，再启动任务。先松开使能再按住，移动时保持使能，松开保持当前目标。扳机需先经过当前夹爪开度再接管。断连或输入服务超时后，重新校准和绑定，点「继续」并重新使能。
4. **录制**。点击「复位并录制」会恢复本轮初态。双臂都松开后先等待物体稳定，再暂停物理和写帧。放置、掉落只记事件。点「结束本轮」后选择保存或放弃，再复位练习。数据保存在 `runs/console/sim-*/`。在「数据与回放」选择 HDF5，执行回放、生成视频或 LeRobot 导出。配置独立模型环境后，导出默认用 CPU 检查 OpenPI 加载，结果在 `build/datasets/local/`。

| 设备 | 平移与姿态 | 使能和夹爪 | 辅助键 |
|---|---|---|---|
| Xbox | 左摇杆 XY，右摇杆纵轴 Z、横轴偏航，十字键控制横滚和俯仰 | LB，RT 比例闭合 | RB 精细，单柄 Y 切臂 |
| 左右 Joy-Con | 摇杆短按切换 XY 和 Z，转动手柄控制姿态 | L/R，ZL/ZR 数字闭合 | 长按摇杆归零，精细切换键可自定义 |
| G7 Pro | 左摇杆 XY，右摇杆纵轴 Z，转动手柄控制姿态 | LB，RT 比例闭合 | RB 精细，右摇杆按下归零，单柄 Y 切臂 |

### 权限和设备诊断

可选规则见 [71-cobot-handsets.rules](../tools/71-cobot-handsets.rules)，项目不会自动安装。Joy-Con IMU 只需对应事件节点的读取权限。G7 Pro 的 USB 写权限用于发送遥测心跳。下列脚本会查找唯一的 `3537:10a8` 接收器并核对节点，已有个人 ACL 时不改动。第一条只检查，第二条由桌面用户执行。请保持终端打开，先在网页释放接收器，再按 Enter 撤销临时授权。

```bash
bash tools/g7-access.sh --check
bash tools/g7-access.sh
```

有线 `3537:10a7` 使用 `bash tools/g7-access.sh --wired --check` 检查，使用 `bash tools/g7-access.sh --wired` 临时授权。有线与无线分别保存量程与按键映射。检测到 `3537:1022` 时不要沿用旧节点。该模式在本机可以读取摇杆，但未返回六轴遥测。切换前请核对手柄版本和备份自定义映射，[开源工具手册](https://github.com/broroeror/gamesir-linux-tools/blob/main/MANUAL.md) 提醒部分机型的分享键与菜单键组合可能清除当前配置的映射与 Shift 层。

也可在控制台未接管时运行 `"$ISAAC_PY" -m cobot_sim.gamesir --claim-10a8 --probe 30`，输出六轴、摇杆和扳机的动态范围，正常退出恢复 xpad。接收器断开时需重连并重新开启。协议参考 [gamesir-linux-tools](https://github.com/broroeror/gamesir-linux-tools/blob/main/vendors/gamesir/models/g7pro/protocol.py) 和 [gamesir-native-linux](https://github.com/RetroGamerGER/gamesir-native-linux/blob/main/docs/STEAM_ACCEL_EXTENSION.md)。G7 Pro 使用主机单调接收时钟，Joy-Con 优先用驱动上报的传感器时间。六轴没有绝对航向基准，长时间操作中可松开使能重新握持。

### 轨迹和限位检查

示教页按左右臂显示使能、夹爪开度和 Joy-Con 当前平移模式。单柄切臂时先松开 LB，按一次 Y，确认页面选中了另一侧再按住 LB。接近桌面时倾斜或张开夹爪也可能使指尖触及保护边界。先沿 Z 轴抬高，再摆正夹爪。遇到关节限位时反向转腕或收回一点，松开使能后可换握。

在「数据与回放」选择手柄录制原件，点击「检查示教与限位」。命令行还支持比较原始轨迹和回放，只有原始文件时可省略 `--replay`。输出包含两臂使能帧数、同时使能帧数、夹爪开度、各路图像变化和回放误差。新录制的 `rollout/teleop/limit_code` 两列依次对应左右臂，0 表示无限制，其他编号见元数据 `limit_codes`。同组的 `input_grip`、`input_quat_xyzw`、`input_velocity` 分别记录校准后的扳机输入、相对握持姿态和末端平移速度指令。分析时按 `enabled` 筛选有效输入。旧文件缺少这些字段时报告会省略对应统计。

```bash
"$ISAAC_PY" -m tools.check_teaching ORIGINAL.hdf5 --replay REPLAY.hdf5 --report validation.json
```

逻辑时长按有效帧数除以录制频率计算。墙钟采样速度另见 `active_median_fps`。使用早期无窗口 GPU 录制前，请核对腕部图像是否随关节运动更新。若画面停留在初始姿态，建议保留原件，用更新后的仿真重新回放生成图像并检查误差。

使用 `"$ISAAC_PY" -m tools.check_disconnect --device cuda:0` 或 `"$ISAAC_PY" -m tools.check_disconnect --mixed` 可分别测试双 Xbox 或 G7 Pro 搭配 Xbox 的模拟输入。测试启动独立的 Isaac 场景与通信目录，检查输入超时后两臂冻结、帧数保持、松开再使能和右夹爪闭合。报告保存在 `build/diagnostics/disconnect-*/validation.json`，标有 `synthetic=true`。实物手柄验收需另行完成。

### 监控、策略和训练

三路机器人相机默认 640×480。勾选「五路观察相机」并点击应用，默认每路 320×240、5 Hz。「逐路设置」可以分别选取分辨率、频率和录像。六视角由五路观察相机和中臂高位画面拼合。关闭后释放观察相机的渲染资源，三路机器人相机继续采集。预览通过共享内存送到独立 MJPEG 编码进程。观察录像单独存入任务目录下的 `reviews_*.h5`，以免不同帧率混入训练数据。

工作站空闲显存低于 1536 MiB 时拒绝新开观察相机，低于 1024 MiB 时请求关闭。阈值只是预警，本地 OpenPI 和原生窗口会占用额外显存。需要跨机器查看时，可从另一台电脑运行 `ssh -N -L 8016:127.0.0.1:8016 用户名@工作站`，然后访问本机控制台地址。该隧道也提供任务控制权限。

本地模型在 [models.json](../cobot_sim/models.json) 登记。权重目录相对 `build/migration`，归一化文件相对权重目录。配置名称须在 OpenPI 环境中存在。远程推理填写支持 RTC v1 的 WebSocket 地址。PPO 页支持续训、评测和曲线。选择环境序号可查看关节和物体位置投影，默认不为多环境启动 RTX 相机。

当前 `step_2000` 对应 `in_the_pot`，任务是开盖、放入物体、重新盖好。网页推理默认使用方块场景指令，手动修改后保存在当前浏览器中。加载模型和启动推理都读取网页指令，切换模型不会自动改写它。手动点「临时使用模型指令」可在当前页面填入模型原始指令，刷新后恢复已保存的网页指令。当前 Isaac 任务只有方块和目标区，两种布局只会改变它们的位置。修改指令不会生成锅具或改变判定条件。使用该权重跑方块场景时，报告中的 `evaluation_scope` 为 `cross_task`，`success_rate` 只衡量方块放置。外部服务的权重无法从地址推断，命令行连接已知权重时可显式提供 `--model-id`。

在「模型部署 → 任务设置」填写每轮推理时长上限，默认 60 个仿真秒，可输入正整数。命令行使用 `--policy-seconds 60`，控制台 API 使用 `policy_seconds`。每轮单独计时，暂停和等待模型响应不消耗仿真时间。该参数仅用于 OpenPI 推理。

两项成功率都要求方块曾被提起，落桌后双臂末端均离开方块超过 70 mm，线速度和角速度低于阈值并持续稳定 0.5 秒。中心落入只检查方块中心是否在绿色方形内，完全落入同时检查旋转后的全部边角。每轮分别记录首次达标时间，中心落入后仍可继续调整，完全落入会提前结束。两项均以已尝试轮数为分母，包括超时、停止和服务失败。完全落入也计入中心落入。

「数据与回放 → 运行报告」展示两项成功率和每轮首次达标时间。`summary.json` 的 `center_success_rate` 和 `full_success_rate` 对应两项成功率，`success_rate` 保持完全落入口径。每轮 HDF5 元数据记录 `center_success_s`、`full_success_s` 和 `elapsed_sim_s`。逐帧 `rollout/post_step_center_placed` 和 `rollout/post_step_full_placed` 是执行该帧动作后的达标状态，图像和关节观测仍为执行前采样。

使用下方 OpenPI 的 `cobot_sim.policy --sample` 命令可向本地模型发送锅具任务的真机短样，检查动作格式与 RTC。短样来自同任务的测试录制。离线推理不执行动作，也不产生任务成功率。

数据页的「OpenPI 加载验证模型」决定导出后的数据加载配置。导出优先保留每段 HDF5 中的任务指令，缺失时用所选模型的默认指令。命令行导出和 `--check-existing` 都可用 `--model` 指定登记名。离线策略探针也支持 `--model`，传入 `--prompt` 可单独覆盖本次探针指令。

观察相机状态按「实测频率 / 设定频率」显示。开启的通道持续参与 RTX 渲染，设定频率控制读取、预览更新和录像。需要降低渲染负载时请关闭不需要的通道。仿真暂停或主循环变慢时，实际频率可能低于设定值。

空闲时可执行下面的独立压力测试。它先循环开关五路观察相机，检查六视角合成与共享缓冲区回收，然后在模拟输入下检查三路不同频率和分辨率的观察相机，其中两路录像。把 `cpu` 换成 `cuda:0` 可切换物理设备，两者都用 RTX 渲染。报告写入 `build/diagnostics/rtx-*/report.json`。

```bash
"$ISAAC_PY" -m tools.check_rtx --cycles 20 --mixed --active --device cpu
```

### AprilTag 离线标定

复制 [标定板模板](../tools/grid.example.json)，填入现场内参、畸变、分辨率、实测标签边长和间距。使用 36h11，标签 ID 从左上角逐行递增，板坐标向右为 X，向下为 Y，Z 指向板内。填入以米为单位的 4×4 齐次变换 `base_from_board`，它把板坐标变换到机器人 URDF 根坐标。标定板须固定。已知板与桌面坐标关系时可补充 `board_from_table`，否则仅输出桌面平面。模板里的空变换不能直接用于求解。

用以下命令生成 A4 横向标定板，按 100% 实际大小打印，关闭适应页面缩放，检查底部标尺是否为 100 mm，再采集照片。

```bash
"$ISAAC_PY" -m tools.print_grid tools/grid.example.json board.svg
"$ISAAC_PY" -m cobot_sim.calibration tools/grid.example.json --extract REAL.hdf5 --every 30 --output runs/grid
# 根据实物修改 runs/grid/samples.json 和筛选的照片后执行
"$ISAAC_PY" -m cobot_sim.calibration runs/grid/samples.json --output runs/grid/solution
```

输入是真机同步记录，需包含 RGB、关节位置与时间戳。保留每张至少看见两个标签、手臂停止时的清晰图像。每侧腕部建议采集 20～30 个绕不同轴旋转的姿态。每路标记独立验证姿态 `holdout=true`，避免同一静止段进入训练和验证。可用实测的 `base_from_mount` 替代关节正运动学。核对 `validation.json` 的像素、毫米和角度误差后，在控制台选择生成的 `optical.json` 或传给 `--optical`。在「相机对齐」比较已去畸变的真机图与相同关节姿态的仿真图。工具不会驱动真机。

抽帧工具会核对图像尺寸和内参，保留可用的相机和双臂话题时间戳。只有确认录制图像是同视场等比缩放时才添加 `--resize-intrinsics`。裁切或视场变化需要重新提供匹配的内参。抽帧默认每五张有效图像标记一张验证图，仍需按不同静止姿态人工复核分组。固定相机可在验证帧单独提供重新实测的 `base_from_board`，用于验证不同板位的空间误差。求解用的照片必须保持板位不变。

用 `"$ISAAC_PY" -m tools.check_calibration` 可以在没有实物标定板时检查三路 AprilTag 图像检测、手眼求解、独立验证和 USD 相机变换。测试使用合成图像，输出在 `build/diagnostics/synthetic-grid-*/`。将该目录的 `optical.json` 传给 `tools.check_disconnect --mixed --optical` 可在独立仿真中验证加载。真机外参需另用现场照片求解。

## OpenPI 与 RTC

本节需要自行取得有权使用的 Task2 资料。仅使用基础仿真时可跳过。示例模型登记在 [models.json](../cobot_sim/models.json) 中，权重和协议实现单独提供。只连接远程服务时也需要两个 Task2 归档中的客户端和 RTC 协议代码。

### 客户端与回环测试

将两个 Task2 归档放进 `real2sim_trans/`，有配套校验文件时先在该目录核验。若只使用远程服务，可跳过包含权重的校验清单。以下步骤会解包到 `build/migration/`。解包程序用 `*.extracted` 标记已完成的归档，更换版本前请移走旧的解包目录。

```bash
"$ISAAC_PY" -m cobot_sim.prepare migration
uv pip install --no-deps --target build/client-deps msgpack==1.1.0
export PYTHONPATH="$PWD:$PWD/build/client-deps:$PWD/build/migration/runtime/openpi/packages/openpi-client/src:$PWD/build/migration/deployment/pi05/common/runtime_lib"
COBOT_TEST_LOOPBACK=1 "$ISAAC_PY" -m unittest discover -s tests -p test_policy_wire.py -v
```

回环测试使用临时 WebSocket 服务，不加载权重。控制台会自动设置客户端模块路径。命令行探针或策略任务需要在当前终端设置上面的 `PYTHONPATH`。

### 本地模型服务

将 `checkpoint-step_2000.tar` 也放进 `real2sim_trans/`。完整资料附带校验文件时先验证，再在独立环境中安装锁定的模型依赖。不要将模型依赖安装进 Isaac 环境。若只需要 LeRobot 导出，可跳过权重解包和启动模型两步。

```bash
(cd real2sim_trans && sha256sum -c SHA256SUMS.txt && sha256sum -c task2-supplement.tar.gz.sha256)
"$ISAAC_PY" -m cobot_sim.prepare migration --checkpoint
uv python install 3.11.14
uv sync --frozen --no-dev --python 3.11.14 --directory build/migration/runtime/openpi
"$ISAAC_PY" -m cobot_sim.launch --python build/migration/runtime/openpi/.venv/bin/python
```

也可直接在控制台加载模型。控制台优先复用已有的 `build/openpi-mirror/bin/python`，否则使用上述 `.venv`。JAX 编译缓存位于 `build/jax-cache/`。请避免同时用命令行和控制台重复启动同一服务。

在另一终端重新设置 `ISAAC_PY` 和客户端 `PYTHONPATH` 后，检查短样、相机与推理延迟。连接其他获授权的服务时，请修改 `--endpoint`，确认允许向其发送图像和状态。

```bash
SAMPLE=build/migration/task2-supplement/sample_task2/episode_000002.first32.hdf5
"$ISAAC_PY" -m cobot_sim.policy --sample "$SAMPLE" --report runs/stage0/policy.json
"$ISAAC_PY" -m cobot_sim.isaac probe --endpoint ws://127.0.0.1:8000 --requests 100 \
  --report runs/stage0/combined_local.json
```

短样探针会发送普通和 RTC 引导请求。联合探针使用独立物理场景、三路相机和合成机器人状态，可加 `--width 320 --height 240` 降低渲染负载。

## 机器人资产检查

构建器基于固定版本的厂家模型生成派生网格，去掉原装立柱和屏幕。可以用 `--body-mesh` 传入已经检查的替代网格。导入时会检查关节树根、活动关节和资产引用。使用 `"$ISAAC_PY" -m cobot_sim.scan --usd build/usd/cobot.usd` 检查驱动和夹爪。迁移包中的后臂姿态和中臂相机姿态是初始值，标定前仍需按实物复核。

## 方块任务与 PPO

以下示例使用基础桌面和快速部署生成的录制。最后一条策略命令需要先配置 OpenPI 客户端并启动模型服务。键盘示教需要图形桌面。

```bash
ASSET=build/usd/cobot.usd
"$ISAAC_PY" -m cobot_sim.rollout script --usd "$ASSET" --episodes 10
"$ISAAC_PY" -m cobot_sim.rollout teleop --usd "$ASSET" --output runs/teleop
"$ISAAC_PY" -m cobot_sim.rollout replay --usd "$ASSET" \
  --replay runs/smoke/episode_1000.hdf5 --output runs/replay
"$ISAAC_PY" -m cobot_sim.ppo --usd "$ASSET" --output runs/ppo/fixed
"$ISAAC_PY" -m cobot_sim.ppo --usd "$ASSET" --evaluate --seed 1000 \
  --checkpoint runs/ppo/fixed/model_final.pt --output runs/ppo/holdout-fixed
"$ISAAC_PY" -m cobot_sim.ppo --usd "$ASSET" --randomized --checkpoint runs/ppo/fixed/model_final.pt \
  --output runs/ppo/randomized
"$ISAAC_PY" -m cobot_sim.ppo --usd "$ASSET" --randomized --evaluate --seed 1000 \
  --checkpoint runs/ppo/randomized/model_final.pt --output runs/ppo/holdout
"$ISAAC_PY" -m cobot_sim.rollout policy --usd "$ASSET" --endpoint ws://127.0.0.1:8000 \
  --model-id step_2000 --episodes 20 --seed 1000 --videos --output runs/pi05/sync10
```

Keyboard teleoperation uses W/S, A/D and Q/E for translation, F to close and R to open. The tool orientation is fixed downward. `--execute-steps 25` changes the synchronous comparison run. `--rtc --rtc-horizon 25` uses sim-tick indexed asynchronous RTC. Every run records its actual evaluated outcome; policy transport success and cube placement are measured separately.

New script and teleoperation runs default to `--layout center-left`, with the cube and placement pad both left of the table centre in the overhead view. Use `--layout original` for the previously validated layout. Replay reads the layout recorded in the HDF5 metadata and uses the original layout for older recordings. OpenPI inference defaults to the gamepad teaching layout, both ready poses and 75 mm gripper gaps. Use `--layout original` to reproduce the previous policy layout and zero joint angles. PPO keeps its original layout.

Add `--review-views --videos` to save fixed overhead, wide overview, left and right oblique, and low side views. Use `--top-down --videos` for the overhead view alone. The review cameras are under `/World/ReviewCameras` in the running scene and their recordings live in `rollout/preview_images`. The policy and LeRobot export use the three robot cameras. By default the high camera on the middle arm aims at the tabletop centre, and the wrist camera roll follows the physical sample images.

To reproduce the state-based PPO curriculum, train the fixed layout and pass its saved checkpoint into the randomized layout. `--warmstart` collects successful DiffIK demonstrations and uses recovery states from policy rollouts to initialize the actor. Evaluation executes the learned actor. Use the same observation profile when resuming or evaluating these checkpoints.

```bash
"$ISAAC_PY" -m cobot_sim.ppo --usd "$ASSET" --device cpu --compact-observations \
  --warmstart --seed 9 --num-envs 12 --iterations 22 --output runs/ppo/recovery-fixed
"$ISAAC_PY" -m cobot_sim.ppo --usd "$ASSET" --device cpu --compact-observations \
  --randomized --seed 11 --num-envs 16 --iterations 15 --fixed-learning-rate --learning-rate 0.00001 \
  --checkpoint runs/ppo/recovery-fixed/model_final.pt --output runs/ppo/recovery-random-conservative
"$ISAAC_PY" -m cobot_sim.ppo --usd "$ASSET" --device cuda:0 --compact-observations \
  --randomized --evaluate --seed 1000 --checkpoint runs/ppo/recovery-random-conservative/model_final.pt \
  --output runs/ppo/recovery-random-gpu
```

HDF5 stores timestamped RGB for all three cameras and the actual absolute robot targets. Export with the pinned OpenPI Python environment, which also runs the loader check. The `--export-only` option writes the pinned LeRobot format before the full OpenPI stack is installed. Keep the collection FPS and RGB dimensions consistent within each dataset.

```bash
build/migration/runtime/openpi/.venv/bin/python -m cobot_sim.export runs/smoke/episode_1000.hdf5
build/migration/runtime/openpi/.venv/bin/python -m cobot_sim.export --check-existing --repo-id local/cobot_cube
```

Use `--optical` with a JSON object keyed by camera. Each entry can supply `mount`, `parent_from_optical` (4×4 matrix, translation in metres), `resolution` (width, height) and `K` (camera matrix). The rollout path uses rectified pinhole inputs. Without calibrated transforms the recorded camera profile is approximate. To publish telemetry, source ROS 2 Jazzy and add `--ros-domain-id 42` or another isolated simulation domain. Topics are under `/cobot_sim`.
