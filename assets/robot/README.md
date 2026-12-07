# Cobot 基础机器人模型

此目录可以独立复制。模型使用通用固定臂姿态和近似相机参数，适用于仿真演示，不含工作站实测标定、示教数据和策略权重。

| 文件 | 用途 |
| --- | --- |
| [cobot.urdf](cobot.urdf) | 61 个连杆、16 个活动关节。将下方两个网格目录与 URDF 放在一起，保留相对路径 |
| `upstream/`、`derived/` | 27 个厂家网格及 1 个去掉原立柱和屏幕的派生网格，共有 83 处网格引用 |
| [cobot.usd](cobot.usd) | 在 Isaac Sim 6.2 中导出，已合并为单个文件，包含机器人、物理属性和三个相机挂点。工作台、方块和目标区由任务代码生成 |
| [cobot.json](cobot.json) | 记录上游版本、关节名称、基座位置、固定臂姿态和网格处理信息 |
| [SHA256SUMS](SHA256SUMS) | 模型、构建报告和所有网格的 SHA-256 校验值 |

在此目录下执行 `sha256sum -c SHA256SUMS` 校验文件。单独使用 URDF 时，加载程序需要支持 COLLADA 和 STL。单独使用 USD 时无需加载 URDF 网格。运行本项目的脚本抓放和手柄示教仍需 URDF 计算逆运动学。

## 来源和改动

原模型来自 [AgileX Robotics / mobile_aloha_sim](https://github.com/agilexrobotics/mobile_aloha_sim/tree/f799ae0192c0c2bbd502ec4d9bbec8c2633acd1a)，版本为 `f799ae0192c0c2bbd502ec4d9bbec8c2633acd1a`。两个上游描述包都在各自的清单中声明 BSD 许可，未注明具体变体。此处保留了 [aloha_new_description 声明](upstream/aloha_new_description/package.xml) 与 [tracer2_description 声明](upstream/tracer2_description/package.xml)。上游模型及网格沿用其原许可。

[构建器](../../cobot_sim/assets.py) 基于 `aloha_tracer2_dabai_dark.urdf` 固定底盘和后臂、添加中间相机臂、调整碰撞几何，并从 `body_v2.dae` 删除原立柱和屏幕。[导入器](../../cobot_sim/isaac.py) 增加驱动参数、接触过滤和相机，检查物理关节和外部引用。重建步骤见[部署文档](../../README.md#从上游重新构建可选)。
