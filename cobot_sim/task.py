"""Isaac Lab task configuration for reusable Cobot tabletop runs.

Import this module only after starting SimulationApp.
"""
import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg
from isaaclab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .control import JOINT_NAMES
from .placement import placement_masks
from .workbench import CUP_HEIGHT, DUCK_LAYOUT, LAYOUTS, PROP_PAIRS, PROPS, TABLE_CENTER_M, TABLE_SIZE_M

TABLE_X, _, TABLE_Z = TABLE_CENTER_M
CUBE_SIZE = .036
CUBE_START = (*LAYOUTS["original"][0], TABLE_Z + CUBE_SIZE / 2 + .002)
TARGET = (*LAYOUTS["original"][1], TABLE_Z + CUBE_SIZE / 2)
TARGET_HALF = .061
MOVE_ARM = "fl"
ARM_JOINTS = [f"{MOVE_ARM}_joint{i}" for i in range(1, 7)]
TCP_OFFSET = (.0, .0, .125)


@configclass
class CobotSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/Ground", init_state=AssetBaseCfg.InitialStateCfg(pos=(0., 0., -.04)),
        spawn=sim_utils.CuboidCfg(size=(100., 100., .08), collision_props=sim_utils.CollisionPropertiesCfg(),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.22, .22, .22))),
    )
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=1500.))
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_X, 0., TABLE_Z - .03)),
        spawn=sim_utils.CuboidCfg(size=(*TABLE_SIZE_M, .06), collision_props=sim_utils.CollisionPropertiesCfg(),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.68, .61, .54))),
    )
    goal = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Goal",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TARGET[0], TARGET[1], TABLE_Z + .001)),
        spawn=sim_utils.CuboidCfg(size=(TARGET_HALF * 2, TARGET_HALF * 2, .001),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.10, .6, .22))),
    )
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube", init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_START),
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE,) * 3, rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.002), mass_props=sim_utils.MassPropertiesCfg(mass=.035),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.9, dynamic_friction=.75),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.21, .50, .87)),
        ),
    )
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot", spawn=sim_utils.UsdFileCfg(
            usd_path="", rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={".*_joint[1-6]": 0., ".*_joint7": .03, ".*_joint8": -.03}),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["(fl|fr)_joint[1-6]"], stiffness=140., damping=24.,
                                       effort_limit_sim=100.),
            "fingers": ImplicitActuatorCfg(joint_names_expr=["(fl|fr)_joint[78]"], stiffness=2500., damping=65.,
                                           effort_limit_sim=40.),
        },
    )


def local_cube(env):
    return env.scene["cube"].data.root_pos_w.torch.to(env.device) - env.scene.env_origins.to(env.device)


def goal_position(env):
    x, y, _ = env.cfg.scene.goal.init_state.pos
    pair = PROP_PAIRS.get(env.cfg.layout)
    if pair:
        return x, y, TABLE_Z + pair.floor + pair.half_height
    return x, y, TARGET[2]


def end_effector(env):
    robot = env.scene["robot"]
    idx = robot.find_bodies(f"{MOVE_ARM}_link6")[0][0]
    from isaaclab.utils.math import quat_apply
    p = robot.data.body_pos_w.torch[:, idx].to(env.device) - env.scene.env_origins.to(env.device)
    q = robot.data.body_quat_w.torch[:, idx].to(env.device)
    return p + quat_apply(q, torch.tensor(TCP_OFFSET, device=p.device).expand_as(p))


def tool_target_in_base(env, local_points):
    from isaaclab.utils.math import subtract_frame_transforms
    robot = env.scene["robot"]
    down_xyzw = local_points.new_tensor([.70710678, .70710678, 0., 0.]).expand_as(robot.data.root_quat_w.torch)
    point, rotation = subtract_frame_transforms(
        robot.data.root_pos_w.torch.to(env.device), robot.data.root_quat_w.torch.to(env.device),
        local_points + env.scene.env_origins.to(env.device), down_xyzw,
    )
    return torch.cat((point, rotation), dim=1)


def task_observation(env):
    robot = env.scene["robot"]
    cube = local_cube(env)
    goal = cube.new_tensor(goal_position(env))
    return torch.cat((robot.data.joint_pos.torch.to(env.device), robot.data.joint_vel.torch.to(env.device),
                      cube - end_effector(env), goal - cube), dim=1)


def open_gap(env):
    robot = env.scene["robot"]
    ids = robot.find_joints([f"{MOVE_ARM}_joint7", f"{MOVE_ARM}_joint8"], preserve_order=True)[0]
    q = robot.data.joint_pos.torch[:, ids].to(env.device)
    return q[:, 0] - q[:, 1]


def compact_task_observation(env):
    cube = local_cube(env)
    velocity = env.scene["cube"].data.root_lin_vel_w.torch.to(env.device)
    goal = cube.new_tensor(goal_position(env))
    return torch.cat((cube - end_effector(env), goal - cube, open_gap(env)[:, None], velocity), dim=1)


def placed(env, require_left=True, track_center=False):
    cube = local_cube(env)
    goal = cube.new_tensor(goal_position(env))
    from isaaclab.utils.math import matrix_from_quat
    rotation = matrix_from_quat(env.scene["cube"].data.root_quat_w.torch.to(env.device))
    pair = PROP_PAIRS.get(env.cfg.layout)
    offset = cube[:, :2] - goal[:2]
    speed = env.scene["cube"].data.root_lin_vel_w.torch.to(env.device).norm(dim=-1)
    angular = env.scene["cube"].data.root_ang_vel_w.torch.to(env.device).norm(dim=-1)
    lifted = (cube[:, 2] > TABLE_Z + .065)
    if not hasattr(env, "_cobot_stable"):
        env._cobot_stable = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env._cobot_lifted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    first = env.episode_length_buf <= 1
    env._cobot_lifted = (env._cobot_lifted & ~first) | lifted
    released = open_gap(env) > (pair.release_gap if pair else CUBE_SIZE + .008)
    if not require_left:
        # Both work arms can act in the VLA profile. Ensure fingers aren't still holding the cube.
        left_tcp = end_effector(env)
        released = (left_tcp - cube).norm(dim=1) > .07
        robot = env.scene["robot"]
        right = robot.find_bodies("fr_link6")[0][0]
        from isaaclab.utils.math import quat_apply
        p = robot.data.body_pos_w.torch[:, right].to(env.device) - env.scene.env_origins.to(env.device)
        q = robot.data.body_quat_w.torch[:, right].to(env.device)
        tcp = p + quat_apply(q, torch.tensor(TCP_OFFSET, device=p.device).expand_as(p))
        released &= (tcp - cube).norm(dim=1) > .07
    settled = (speed < .03) & (angular < .2) & released & env._cobot_lifted & ~first
    if pair:
        # Test the rotated hull against the circular rim, including tilted poses.
        if not hasattr(env, "_item_hull"):
            from pxr import Usd, UsdGeom
            from scipy.spatial import ConvexHull
            import numpy as np
            stage = Usd.Stage.Open(str(PROPS / f"{pair.item.lower()}.usd"))
            points = np.asarray(UsdGeom.Mesh.Get(stage, f"/{pair.item}/Surface").GetPointsAttr().Get())
            env._item_hull = cube.new_tensor(points[ConvexHull(points).vertices])
        hull = env._item_hull @ rotation.transpose(1, 2)
        bottom = cube[:, 2] + hull[:, :, 2].amin(dim=1)
        settled &= (bottom - TABLE_Z - pair.floor).abs() < .006
        if env.cfg.layout == DUCK_LAYOUT:
            settled &= cube[:, 2] + hull[:, :, 2].amax(dim=1) < TABLE_Z + CUP_HEIGHT
        center = settled & (offset.norm(dim=1) <= pair.inner_radius)
        full = center & ((hull[:, :, :2] + offset[:, None]).norm(dim=2).amax(dim=1) <= pair.inner_radius)
    else:
        extent = (CUBE_SIZE / 2) * rotation.abs().sum(dim=-1)
        settled &= (cube[:, 2] - extent[:, 2] - TABLE_Z).abs() < .006
        center, full = placement_masks(offset.abs(), extent[:, :2], TARGET_HALF, settled)
    minimum = math.ceil(.5 / env.step_dt)
    env._cobot_stable = torch.where(full, env._cobot_stable + 1, 0)
    if track_center:
        if not hasattr(env, "_cobot_center_stable"):
            env._cobot_center_stable = torch.zeros_like(env._cobot_stable)
        env._cobot_center_stable = torch.where(center, env._cobot_center_stable + 1, 0)
        # ManagerBasedRLEnv resets terminal environments before step() returns.
        # These computed tensors keep the actual post-action pose and both metrics.
        env._cobot_placement = (cube, left_tcp if not require_left else end_effector(env),
                                env._cobot_center_stable >= minimum, env._cobot_stable >= minimum)
    return env._cobot_stable >= minimum


def dropped(env):
    return local_cube(env)[:, 2] < TABLE_Z - .10


def approach(env):
    return 1 - torch.tanh((local_cube(env) - end_effector(env)).norm(dim=-1) / .1)


def pinch(env):
    distance = (local_cube(env) - end_effector(env)).norm(dim=-1)
    gap = open_gap(env)
    contact_gap = 1 - torch.tanh((gap - CUBE_SIZE).abs() / .012)
    return contact_gap * (1 - torch.tanh(distance / .025))


def transport(env):
    cube = local_cube(env)
    goal = cube.new_tensor(goal_position(env))
    lift_fraction = ((cube[:, 2] - TABLE_Z - CUBE_SIZE / 2 - .003) / .060).clamp(0., 1.)
    return lift_fraction * (1. + 2. * (1 - torch.tanh((cube[:, :2] - goal[:2]).norm(dim=-1) / .14)))


def anchor_clones(env, env_ids):
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = env.sim.stage
    transforms = UsdGeom.XformCache()
    for path in env.scene.env_prim_paths:
        joint = UsdPhysics.FixedJoint.Get(stage, f"{path}/Robot/Physics/root_joint")
        body = stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
        origin = transforms.GetLocalToWorldTransform(body).ExtractTranslation()
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(*origin))


def reset_holdout_cube(env, env_ids, seeds, pose_range):
    import numpy as np
    from isaaclab.utils.math import quat_from_euler_xyz

    cube = env.scene["cube"]
    poses = cube.data.default_root_pose.torch[env_ids].clone()
    low, high = zip(*(pose_range[axis] for axis in ("x", "y", "yaw")), strict=True)
    indices = range(len(seeds))[env_ids] if isinstance(env_ids, slice) else env_ids.tolist()
    offsets = poses.new_tensor([np.random.default_rng(seeds[index]).uniform(low, high).tolist()
                                for index in indices])
    poses[:, :3] += env.scene.env_origins[env_ids]
    poses[:, :2] += offsets[:, :2]
    zero = torch.zeros_like(offsets[:, 2])
    poses[:, 3:] = quat_from_euler_xyz(zero, zero, offsets[:, 2])
    cube.write_root_pose_to_sim_index(root_pose=poses, env_ids=env_ids)


@configclass
class Observations:
    @configclass
    class Policy(ObservationGroupCfg):
        state = ObservationTermCfg(func=task_observation)
    policy: Policy = Policy()


@configclass
class Events:
    reset_scene = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")


@configclass
class Rewards:
    reach = RewardTermCfg(func=approach, weight=1.)
    pinch = RewardTermCfg(func=pinch, weight=.25)
    move = RewardTermCfg(func=transport, weight=.25)
    success = RewardTermCfg(func=mdp.is_terminated_term, params={"term_keys": "success"}, weight=1200.)
    action_rate = RewardTermCfg(func=mdp.action_rate_l2, weight=-.001)


@configclass
class Done:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    success = TerminationTermCfg(func=placed)
    drop = TerminationTermCfg(func=dropped)


@configclass
class JointActions:
    joints = mdp.JointPositionActionCfg(asset_name="robot", joint_names=list(JOINT_NAMES),
                                        use_default_offset=False, preserve_order=True)


@configclass
class IkActions:
    arm = mdp.DifferentialInverseKinematicsActionCfg(
        asset_name="robot", joint_names=ARM_JOINTS, body_name=f"{MOVE_ARM}_link6",
        body_offset=mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=TCP_OFFSET),
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False,
                                               ik_method="dls", ik_params={"lambda_val": .05}),
    )
    fingers = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[f"{MOVE_ARM}_joint7", f"{MOVE_ARM}_joint8"],
                                         use_default_offset=False, preserve_order=True)


@configclass
class CobotTaskCfg(ManagerBasedRLEnvCfg):
    layout: str = "original"
    scene: CobotSceneCfg = CobotSceneCfg(num_envs=1, env_spacing=2.5)
    observations: Observations = Observations()
    events: Events = Events()
    rewards: Rewards = Rewards()
    terminations: Done = Done()
    actions: JointActions | IkActions = JointActions()

    def __post_init__(self):
        self.episode_length_s = 25.
        self.decimation = 4
        self.sim.dt = 1. / 120
        self.sim.render_interval = self.decimation


def configure(usd, device, *, mode="joint", count=1, fps=30, seed=0, randomized=False, workbench=None,
              holdout_seeds=(), layout="original", dual=None):
    cfg = CobotTaskCfg()
    cfg.scene.robot.spawn.usd_path = str(usd.resolve())
    cube_xy, target_xy = LAYOUTS[layout]
    cfg.layout = layout
    pair = PROP_PAIRS.get(layout)
    if pair:
        # Keep the scene keys used by observations, reset events and recordings.
        cfg.scene.cube = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/" + pair.item,
            init_state=RigidObjectCfg.InitialStateCfg(pos=(*cube_xy, TABLE_Z + pair.half_height + .002)),
            spawn=sim_utils.UsdFileCfg(usd_path=str(PROPS / f"{pair.item.lower()}.usd"),
                                       collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.002)),
        )
        cfg.scene.goal = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/" + pair.container,
            init_state=AssetBaseCfg.InitialStateCfg(pos=(*target_xy, TABLE_Z)),
            spawn=sim_utils.UsdFileCfg(usd_path=str(PROPS / f"{pair.container.lower()}.usd"),
                                       collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.002)),
        )
    else:
        cfg.scene.cube.init_state.pos = (*cube_xy, CUBE_START[2])
        cfg.scene.goal.init_state.pos = (*target_xy, TABLE_Z + .001)
    if workbench is not None:
        cfg.scene.table = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Table",
                                      init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_X, 0., 0.)),
                                      spawn=sim_utils.UsdFileCfg(usd_path=str(workbench.resolve())))
    cfg.scene.num_envs = count
    if count > 1:
        # PhysX replication leaves the world-side frame of a fixed joint at
        # the source pose. Author each clone's world anchor before physics loads.
        cfg.scene.replicate_physics = False
        cfg.events.anchor_clones = EventTermCfg(func=anchor_clones, mode="prestartup")
    cfg.sim.device = device
    cfg.seed = seed
    cfg.decimation = 120 // fps
    cfg.sim.render_interval = cfg.decimation
    if mode in {"gamepad", "policy_ready"}:
        cfg.scene.robot.init_state.joint_pos = {
            **{f"{arm.side}_joint{i}": float(angle)
               for arm in dual.arms for i, angle in enumerate(arm.ready, 1)},
            ".*_joint7": .0375,
            ".*_joint8": -.0375,
        }
        cfg.terminations.success.params = {"require_left": False}
    elif mode != "joint":
        if mode == "ik":
            cfg.actions = IkActions()
        start_left = (-.31, 1.51, -.95, 0., 1.025, -.31)
        start_right = (0., 0., 0., 0., 0., 0.)
        cfg.scene.robot.init_state.joint_pos = {
            **dict(zip(ARM_JOINTS, start_left, strict=True)),
            **{f"fr_joint{i}": value for i, value in enumerate(start_right, 1)},
            ".*_joint7": .0375,
            ".*_joint8": -.0375,
        }
    else:
        cfg.terminations.success.params = {"require_left": False}
    if mode == "gamepad":
        # ManagerBasedRLEnv resets immediately on any termination; event-only profile.
        cfg.terminations.time_out = cfg.terminations.success = cfg.terminations.drop = None
        # Neither manual control nor replay consumes PPO shaping rewards.
        cfg.rewards.success = cfg.rewards.reach = cfg.rewards.pinch = None
        cfg.rewards.move = cfg.rewards.action_rate = None
    if randomized:
        limits = {"x": (-.022, .022), "y": (-.026, .026), "yaw": (-.12, .12)}
        if holdout_seeds:
            cfg.events.reset_cube = EventTermCfg(func=reset_holdout_cube, mode="reset",
                                                 params={"seeds": holdout_seeds, "pose_range": limits})
        else:
            cfg.events.reset_cube = EventTermCfg(func=mdp.reset_root_state_uniform, mode="reset",
                                                 params={"asset_cfg": SceneEntityCfg("cube"), "pose_range": limits,
                                                         "velocity_range": {}})
    return cfg
