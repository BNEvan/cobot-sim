# Cobot Sim 使用指南

先按 [README](../README.md) 完成环境安装和检查。以下命令在仓库根目录运行，沿用已导出的 `ISAAC_PY`。

## 本机仿真控制台与手柄示教

### 快速启动和退出

在工作站终端运行以下命令。脚本会自动打开 [本机控制台](http://127.0.0.1:8016/)，使用 `./start.sh --no-browser` 可跳过打开浏览器。

```bash
./start.sh
```

保持终端打开，在网页选择任务并点击「启动任务」。需要本地 OpenPI 推理时，先在「模型部署」加载模型。手柄校准、录像浏览和图像对比可以独立运行，无需预先启动 Isaac Sim。

结束时先保存需要保留的示教，在启动终端按一次 **Ctrl+C**，等待返回命令行。控制台会停止仿真和自己启动的模型、手柄及预览进程，释放已接管的 G7 接口。关闭网页不会停止服务。

如果之前通过 `systemd-run` 启动了本项目的 `cobot-console-session.service`，脚本会复用这个后台会话，Ctrl+C 也会关闭它。若其他终端已直接启动控制台，请回原终端退出。

### 按项目目录浏览数据与回放

在本地 `runs/` 下为每个项目建一个子目录。可以直接存放示教和视频，也可以按日期或实验名称再分批次。例如，下面的项目有一个名为 `第一批` 的批次。

```text
runs/桌面整理/第一批/
├── episodes/episode_000001.hdf5
├── previews/episode_000001.mp4
├── videos/episode_000001/cam_high.mp4
├── videos/episode_000001/cam_left_wrist.mp4
└── summary.json
```

在[数据与回放](http://127.0.0.1:8016/#files)点击「刷新资源」，选择「项目目录」及可选的「批次目录」。网页只展示当前目录的示教、录像和报告。文件可按编号、名称或标签搜索。选中示教后，在播放器下方切换录像或相机。网页会记住上次选择，也可以复制地址栏链接定位到同一条记录。

建议示教和录像使用相同的文件名前缀，例如 `episode_000001.hdf5` 和 `episode_000001.mp4`。多视角录像放在示教同名目录里。同批次也支持按唯一编号匹配，如 `01_demo.mp4`。只有视频或只有示教也会显示。新项目无需注册，可选的 `project.json` 支持用 `name` 设置项目显示名，用 `labels` 将相对文件路径映射到搜索标签。

方块历史批次集中在 `runs/cube/<批次>/`。策略对照实验的三路原始 RGB 保存在每条 HDF5 中。要恢复某轮的分相机 MP4，可在「数据与回放」选中该轮导出，也可执行以下命令（需安装 FFmpeg）。

```bash
"$ISAAC_PY" -m cobot_sim.video runs/pi05/sync10/episode_1001.hdf5 runs/pi05/sync10/video_1001
```

### 小黄鸭与蓝杯

在「任务布局」中选择「小黄鸭与蓝杯」，可以用自动脚本、手柄、键盘或 OpenPI 操作。左侧的[小黄鸭](../assets/tabletop/duck.usd)面向右侧的[蓝杯](../assets/tabletop/cup.usd)，相距约 25 cm。杯子固定在桌面，杯口敞开，杯底保留直径 20 mm 的通孔。按照片比例估算，小黄鸭长约 56 mm、宽 46 mm、高 45 mm，仿真质量设为 38 g。杯口外径 92 mm，高 110 mm。杯身印花为简化图案。

以下命令执行一次抓放。若有重建工作台，可追加 `--workbench build/workbench.usda`。网页会自动使用可用的重建工作台。

```bash
"$ISAAC_PY" -m cobot_sim.rollout script --layout duck-cup --top-down --output runs/duck-cup
```

也可以单独打开[格纹桌面场景](../assets/tabletop/duck_cup_scene.usd)，选择 `/World/Side` 或 `/World/Above` 查看。这个文件内含模型、桌面和灯光，可独立于机械臂和本机重建文件使用。需要重建资产时运行 `"$ISAAC_PY" tools/build_tabletop.py`。

### 双臂小黄鸭示教数据

在本地构建的机器人和重建工作台齐备时，从仓库根目录运行以下命令。采集器使用仿真默认相机挂点。以 20 Hz 保存三路 640 × 480 RGB、双臂 14 维状态与绝对动作。默认 100 条包含 60 条单臂和 40 条夹杯沿协作示教。再次执行同一采集命令可从已保存的成功轨迹续采。

```bash
"$ISAAC_PY" -m cobot_sim.duck_collect --count 100 --seed 202612080 \
  --output runs/duck_table_edge
"$ISAAC_PY" -m tools.duck_previews --source runs/duck_table_edge --count 100
"$ISAAC_PY" -m tools.check_duck_grasps --source runs/duck_table_edge
"$ISAAC_PY" -m cobot_sim.duck_collect --replay runs/duck_table_edge/episodes/episode_00000?.hdf5 \
  --output runs/duck_table_edge/review
```

中臂相机当前默认旋转为 `[-30°, 0°, 0°]`。调整视角后，使用独立输出目录采集新数据。已有示教可单独更新预览，以下命令在 Isaac Sim 中按每帧记录的关节状态和物体位姿渲染高位画面，并与该帧的左右腕原图合成。夹爪两指的位置由开度对称还原。输出目录包含 `previews/` 和 `videos.json`，不会改写 HDF5 和 LeRobot 中的原始训练图像。直接运行 `tools.duck_previews` 会用 HDF5 内的原始视角覆盖同名视频。

```bash
"$ISAAC_PY" -m tools.render_duck_previews --source runs/duck_table_edge --output build/duck_preview_render
```

每个 HDF5 的 `metadata_json` 记录初始场景和物性。`scene.arm` 为抓鸭侧，0 代表左臂，1 代表右臂。`rollout/duck_pose` 和 `rollout/cup_pose` 保存以米为单位的 XYZ 和 XYZW 四元数。`rollout/phase` 保存控制阶段。回放从记录的初态重新执行动作，物理接触的差异可能改变落点。查看 `replay.json` 中的误差和判定。

鸭子直立放置，初始朝向 `scene.yaw` 以弧度记录，从四个方向分层采样，每个方向随机偏转 ±30°。通过改变鸭子摆放方向，100 条中分别安排 50 次偏头尾和 50 次偏身体两侧的夹取。读取旧示教的初始布局试录时，忽略旧的 `scene.wrist_yaw`。

自动脚本和示教采集都优先让两指连线在桌面上的投影平行于桌面近边（世界 Y 轴）。逆运动学求解会兼顾抓取位置、腕关节转角和指尖净空，允许小幅转腕、俯仰和侧倾。鸭子的朝向和夹取标签不参与手腕控制。抓取点高出桌面 21.5 mm，目标开度 37 mm，接触后的实际开度由物理仿真决定。

鸭子由刚体核心和六段柔顺碰撞面近似。接触面具有弹性、阻尼、侧向摩擦和抗扭摩擦，外观网格不随挤压变形。采集器按 20 Hz 比较夹紧结束到松开前鸭子在夹爪坐标系内的位姿，相对位移超过 1 mm 或相对转角超过 2° 的轨迹会被剔除。物性保存在 `config.duck_physics`，实测数据保存在 `grip_metrics`。新旧物性或控制配置不同，须分目录采集。

运行 `tools.check_duck_grasps` 可复核方向和滑移，结果保存在 `grasps.json`。`grip_axis_deg` 是夹紧时两指连线在桌面上的投影与近边的夹角。原始中臂视角下，`projected_edge_deg` 记录根据相机挂点和关节状态投影到画面后的夹角。网页「数据与回放」中选择对应项目目录，即可按编号、场景、抓鸭侧和夹法搜索。

在本地 OpenPI 环境中导出并逐条核验。新一批数据使用独立的输出目录和 `--repo-id`。

```bash
export JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/build/migration/runtime/openpi/src:$PWD/build/migration/runtime/openpi/packages/openpi-client/src"
build/openpi-mirror/bin/python -m cobot_sim.export --repo-id local/duck_table_edge runs/duck_table_edge/episodes/episode_*.hdf5
build/openpi-mirror/bin/python -m tools.check_duck_dataset --repo-id local/duck_table_edge --source runs/duck_table_edge
```

### 土豆与浅盘

在「任务设置」的「任务布局」中选「土豆与浅盘」，然后启动自动脚本、手柄示教、键盘示教或 OpenPI 推理。回放时选「按任务或录制配置」即可恢复录制时的布局。原有默认布局和 PPO 仍使用方块。

从命令行运行一次自动抓放可用以下命令。有重建工作台时可追加 `--workbench build/workbench.usda`。

```bash
"$ISAAC_PY" -m cobot_sim.rollout script --layout potato-plate --top-down --output runs/potato-plate
```

俯视时左侧的[土豆](../assets/tabletop/potato.usd)是可抓取刚体，右侧的[浅盘](../assets/tabletop/plate.usd)固定在桌面，盘底和盘沿都有碰撞。两者中心相距约 19 cm。照片没有标尺，土豆按 90 × 63 × 50 mm、145 g 建模，盘外径约 160 mm，高约 20 mm。可修改 [建模脚本](../tools/build_tabletop.py) 后运行 `"$ISAAC_PY" tools/build_tabletop.py` 重新生成。改变尺寸时需同步核对 [工作台参数](../cobot_sim/workbench.py) 中的初始高度、盘底厚度和内径。

为兼容旧版录制，HDF5 中的 `rollout/cube_pos_m` 记录当前可抓取物体的位置。可用元数据 `layout` 区分方块、土豆和小黄鸭。

### 手动检查与启动

服务仅监听本机。启动仿真前请确认 `nvidia-smi -L` 正常，且已按 README 检查模型。需要单独检测手柄或调试控制台时，可在项目根目录运行以下命令。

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

当前 `step_2000` 对应 `in_the_pot`，任务是开盖、放入物体、重新盖好。网页推理按任务布局提供默认指令，方块、土豆和小黄鸭的自定义指令分别保存在当前浏览器中。加载模型和启动推理都读取网页指令，切换模型不会自动改写它。手动点「临时使用模型指令」可在当前页面填入模型原始指令，刷新后恢复已保存的网页指令。修改指令不会生成锅具或改变判定条件。使用该权重跑方块、土豆或小黄鸭场景时，报告中的 `evaluation_scope` 为 `cross_task`，`success_rate` 只衡量所选布局的放置任务。外部服务的权重无法从地址推断，命令行连接已知权重时可显式提供 `--model-id`。

在「模型部署 → 任务设置」填写每轮推理时长上限，默认 60 个仿真秒，可输入正整数。命令行使用 `--policy-seconds 60`，控制台 API 使用 `policy_seconds`。每轮单独计时，暂停和等待模型响应不消耗仿真时间。该参数仅用于 OpenPI 推理。

两项成功率都要求物体曾被提起，放下后双臂末端均离开物体超过 70 mm，线速度和角速度低于阈值并持续稳定 0.5 秒。方块场景的中心落入检查方块中心是否在绿色方形内，完全落入同时检查旋转后的全部边角。土豆场景要求土豆停在盘底高度，中心落入检查土豆中心是否在盘沿内，完全落入检查整个轮廓。小黄鸭需落到杯底且整体低于杯沿，中心落入检查鸭身中心，完全落入检查整个轮廓是否在杯口内。每轮分别记录首次达标时间，中心落入后仍可继续调整，完全落入会提前结束。两项均以已尝试轮数为分母，包括超时、停止和服务失败。完全落入也计入中心落入。

「数据与回放 → 运行报告」展示两项成功率和每轮首次达标时间。`summary.json` 的 `center_success_rate` 和 `full_success_rate` 对应两项成功率，`success_rate` 保持完全落入口径。每轮 HDF5 元数据记录 `center_success_s`、`full_success_s` 和 `elapsed_sim_s`。逐帧 `rollout/post_step_center_placed` 和 `rollout/post_step_full_placed` 是执行该帧动作后的达标状态，图像和关节观测仍为执行前采样。

使用下方 OpenPI 的 `cobot_sim.policy --sample` 命令可向本地模型发送锅具任务的真机短样，检查动作格式与 RTC。短样来自同任务的测试录制。离线推理不执行动作，也不产生任务成功率。

数据页的「OpenPI 加载验证模型」决定导出后的数据加载配置。导出优先保留每段 HDF5 中的任务指令，缺失时用所选模型的默认指令。命令行导出和 `--check-existing` 都可用 `--model` 指定登记名。离线策略探针也支持 `--model`，传入 `--prompt` 可单独覆盖本次探针指令。

观察相机状态按「实测频率 / 设定频率」显示。开启的通道持续参与 RTX 渲染，设定频率控制读取、预览更新和录像。需要降低渲染负载时请关闭不需要的通道。仿真暂停或主循环变慢时，实际频率可能低于设定值。

空闲时可执行下面的独立压力测试。它先循环开关五路观察相机，检查六视角合成与共享缓冲区回收，然后在模拟输入下检查三路不同频率和分辨率的观察相机，其中两路录像。把 `cpu` 换成 `cuda:0` 可切换物理设备，两者都用 RTX 渲染。报告写入 `build/diagnostics/rtx-*/report.json`。

```bash
"$ISAAC_PY" -m tools.check_rtx --cycles 20 --mixed --active --device cpu
```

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

构建器基于固定版本的厂家模型生成派生网格，去掉原装立柱和屏幕。可以用 `--body-mesh` 传入已经检查的替代网格。导入时会检查关节树根、活动关节和资产引用。使用 `"$ISAAC_PY" -m cobot_sim.scan` 检查驱动和夹爪。迁移包中的后臂姿态和中臂相机姿态是初始值，标定前仍需按实物复核。

## 方块任务与 PPO

以下示例使用基础桌面和快速部署生成的录制。最后一条策略命令需要先配置 OpenPI 客户端并启动模型服务。键盘示教需要图形桌面。

```bash
"$ISAAC_PY" -m cobot_sim.rollout script --episodes 10
"$ISAAC_PY" -m cobot_sim.rollout teleop --output runs/teleop
"$ISAAC_PY" -m cobot_sim.rollout replay \
  --replay runs/smoke/episode_1000.hdf5 --output runs/replay
"$ISAAC_PY" -m cobot_sim.ppo --output runs/ppo/fixed
"$ISAAC_PY" -m cobot_sim.ppo --evaluate --seed 1000 \
  --checkpoint runs/ppo/fixed/model_final.pt --output runs/ppo/holdout-fixed
"$ISAAC_PY" -m cobot_sim.ppo --randomized --checkpoint runs/ppo/fixed/model_final.pt \
  --output runs/ppo/randomized
"$ISAAC_PY" -m cobot_sim.ppo --randomized --evaluate --seed 1000 \
  --checkpoint runs/ppo/randomized/model_final.pt --output runs/ppo/holdout
"$ISAAC_PY" -m cobot_sim.rollout policy --endpoint ws://127.0.0.1:8000 \
  --model-id step_2000 --episodes 20 --seed 1000 --videos --output runs/pi05/sync10
```

Keyboard teleoperation uses W/S, A/D and Q/E for translation, F to close and R to open. The tool orientation is fixed downward. `--execute-steps 25` changes the synchronous comparison run. `--rtc --rtc-horizon 25` uses sim-tick indexed asynchronous RTC. Every run records its actual evaluated outcome; policy transport success and cube placement are measured separately.

New script and teleoperation runs default to `--layout center-left`, with the cube and placement pad both left of the table centre in the overhead view. Use `--layout original` for the previously validated layout. Replay reads the layout recorded in the HDF5 metadata and uses the original layout for older recordings. OpenPI inference defaults to the gamepad teaching layout, both ready poses and 75 mm gripper gaps. Use `--layout original` to reproduce the previous policy layout and zero joint angles. PPO keeps its original layout.

Add `--review-views --videos` to save fixed overhead, wide overview, left and right oblique, and low side views. Use `--top-down --videos` for the overhead view alone. The review cameras are under `/World/ReviewCameras` in the running scene and their recordings live in `rollout/preview_images`. The policy and LeRobot export use the three robot cameras.

The three default optical poses are fixed relative to their camera mounts. The wrist views place the fingertips in the lower half of the frame. The high view uses the table edge and left wrist housing in the Task2 sample as approximate references.

To reproduce the state-based PPO curriculum, train the fixed layout and pass its saved checkpoint into the randomized layout. `--warmstart` collects successful DiffIK demonstrations and uses recovery states from policy rollouts to initialize the actor. Evaluation executes the learned actor. Use the same observation profile when resuming or evaluating these checkpoints.

```bash
"$ISAAC_PY" -m cobot_sim.ppo --device cpu --compact-observations \
  --warmstart --seed 9 --num-envs 12 --iterations 22 --output runs/ppo/recovery-fixed
"$ISAAC_PY" -m cobot_sim.ppo --device cpu --compact-observations \
  --randomized --seed 11 --num-envs 16 --iterations 15 --fixed-learning-rate --learning-rate 0.00001 \
  --checkpoint runs/ppo/recovery-fixed/model_final.pt --output runs/ppo/recovery-random-conservative
"$ISAAC_PY" -m cobot_sim.ppo --device cuda:0 --compact-observations \
  --randomized --evaluate --seed 1000 --checkpoint runs/ppo/recovery-random-conservative/model_final.pt \
  --output runs/ppo/recovery-random-gpu
```

HDF5 stores timestamped RGB for all three cameras and the actual absolute robot targets. Export with the pinned OpenPI Python environment, which also runs the loader check. The `--export-only` option writes the pinned LeRobot format before the full OpenPI stack is installed. Keep the collection FPS and RGB dimensions consistent within each dataset.

```bash
build/migration/runtime/openpi/.venv/bin/python -m cobot_sim.export runs/smoke/episode_1000.hdf5
build/migration/runtime/openpi/.venv/bin/python -m cobot_sim.export --check-existing --repo-id local/cobot_cube
```

To publish telemetry, source ROS 2 Jazzy and add `--ros-domain-id 42` or another isolated simulation domain. Topics are under `/cobot_sim`.
