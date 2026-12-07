"""Train or evaluate state-only PPO with Isaac Lab and RSL-RL."""
import ssl
import argparse
import json
from pathlib import Path
import subprocess

from .robot_files import default_usd


def runner_config(seed, device, max_iterations, initial_std, warmstart=False):
    from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

    return RslRlOnPolicyRunnerCfg(
        seed=seed, device=device, num_steps_per_env=32, max_iterations=max_iterations, save_interval=50,
        experiment_name="cobot_cube", obs_groups={"actor": ["policy"], "critic": ["policy"]},
        actor=RslRlMLPModelCfg(hidden_dims=[128, 128, 64], activation="elu", obs_normalization=True,
                               distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=initial_std)),
        critic=RslRlMLPModelCfg(hidden_dims=[128, 128, 64], activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(num_learning_epochs=5, num_mini_batches=4,
                                      learning_rate=1e-4 if warmstart else 3e-4,
                                      schedule="fixed" if warmstart else "adaptive", gamma=.99, lam=.95,
                                      entropy_coef=.005,
                                      desired_kl=.01, max_grad_norm=1., value_loss_coef=1.,
                                      use_clipped_value_loss=True, clip_param=.2),
    )


def ppo_actions():
    import torch
    from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
    from isaaclab.managers import ActionTerm, ActionTermCfg
    from isaaclab.utils import configclass
    from .task import IkActions, MOVE_ARM, end_effector, tool_target_in_base

    class DeltaPoseAndGripper(ActionTerm):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.arm = DifferentialInverseKinematicsAction(IkActions().arm, env)
            self.fingers = self._asset.find_joints([f"{MOVE_ARM}_joint7", f"{MOVE_ARM}_joint8"],
                                                  preserve_order=True)[0]
            self.command = torch.zeros((self.num_envs, 4), device=self.device)
            self.target = torch.zeros_like(self.command)
            self.gap = torch.zeros((self.num_envs, 2), device=self.device)

        @property
        def action_dim(self):
            return 4

        @property
        def raw_actions(self):
            return self.command

        @property
        def processed_actions(self):
            return self.target

        def process_actions(self, actions):
            self.command[:] = actions
            self.target[:] = actions.clamp(-1., 1.)
            point = end_effector(self._env) + self.target[:, :3] * .025
            point[:, 0].clamp_(.37, .69)
            point[:, 1].clamp_(.12, .48)
            point[:, 2].clamp_(.767, 1.00)
            self.arm.process_actions(tool_target_in_base(self._env, point))
            half = (self.target[:, 3] + 1) * .02
            self.gap[:, 0] = half
            self.gap[:, 1] = -half

        def apply_actions(self):
            self.arm.apply_actions()
            self._asset.set_joint_position_target_index(target=self.gap, joint_ids=self.fingers)

        def reset(self, env_ids=None):
            selected = slice(None) if env_ids is None else env_ids
            self.command[selected] = 0.
            self.target[selected] = 0.
            self.arm.reset(env_ids)

    @configclass
    class DeltaCfg(ActionTermCfg):
        class_type: type = DeltaPoseAndGripper
        asset_name: str = "robot"

    @configclass
    class Actions:
        move: DeltaCfg = DeltaCfg()

    return Actions()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, default=default_usd())
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("runs/ppo"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--randomized", action="store_true")
    parser.add_argument("--pregrasp", action="store_true", help="Start above the pickup point with open fingers")
    parser.add_argument("--warmstart", action="store_true", help="Initialize the actor from successful IK demos")
    parser.add_argument("--compact-observations", action="store_true", help="Use task geometry, aperture and cube velocity")
    parser.add_argument("--fixed-learning-rate", action="store_true", help="Keep the rate fixed when resuming a checkpoint")
    parser.add_argument("--learning-rate", type=float, help="Override the optimizer rate, including on resume")
    parser.add_argument("--gui",action="store_true")
    parser.add_argument("--channel")
    parser.add_argument("--observe",type=int,default=-1)
    args = parser.parse_args()
    if args.observe >= (20 if args.evaluate else args.num_envs):
        parser.error("Invalid environment index")
    if not args.usd.is_file() or min(args.num_envs, args.iterations) <= 0:
        parser.error("Supply a valid USD and positive environment and iteration counts")
    if args.evaluate and not args.checkpoint:
        parser.error("Evaluation requires --checkpoint")
    if args.warmstart and args.checkpoint:
        parser.error("A new actor is required for --warmstart")
    if args.learning_rate is not None and not 0 < args.learning_rate < 1:
        parser.error("--learning-rate must be between zero and one")
    if subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode:
        raise SystemExit("Isaac Lab PPO requires a GPU visible to this process")

    from isaaclab.app import launch_simulation
    from isaaclab_physx.physics import PhysxCfg

    with launch_simulation(PhysxCfg(), {"headless": not args.gui, "device": args.device}) as physics:
        import torch
        from .isaac_compat import unwrap_warp_proxies
        unwrap_warp_proxies()
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab_rl.rsl_rl import (
            RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg,
        )
        from .task import TARGET, compact_task_observation, configure

        seeds = tuple(range(args.seed, args.seed + 20)) if args.evaluate else ()
        config = configure(args.usd, args.device, mode="ik", count=len(seeds) or args.num_envs,
                           seed=args.seed, randomized=args.randomized, holdout_seeds=seeds)
        config.sim.physics = physics
        if args.gui:
            from isaaclab_visualizers.kit import KitVisualizerCfg
            config.sim.visualizer_cfgs = [KitVisualizerCfg(headless=False)]
        config.actions = ppo_actions()
        if args.compact_observations:
            config.observations.policy.state.func = compact_task_observation
        if args.pregrasp:
            # Open-finger joint pose above the pickup point, measured during
            # the successful expert trajectory. The cube stays on the table.
            pregrasp = (-.384, 1.598, -.951, 0., 1.012, -.384)
            config.scene.robot.init_state.joint_pos.update({f"fl_joint{i}": value
                                                            for i, value in enumerate(pregrasp, 1)})
        args.output.mkdir(parents=True, exist_ok=True)
        env = RslRlVecEnvWrapper(ManagerBasedRLEnv(config), clip_actions=1.)
        try:
            if not env.unwrapped.scene["robot"].is_fixed_base:
                raise ValueError("PhysX did not recognize the Cobot as fixed-base. Regenerate the robot USD.")
            initial_std = .06 if args.warmstart else (.25 if args.pregrasp else .5)
            agent = handle_deprecated_rsl_rl_cfg(runner_config(args.seed, args.device, args.iterations, initial_std,
                                                               warmstart=args.warmstart or args.fixed_learning_rate),
                                                 check_rsl_rl_version())
            runner = create_rsl_rl_runner(env, agent, log_dir=str(args.output))
            if args.channel:
                from .training import monitor
                monitor(runner,env,args)
            if args.checkpoint:
                runner.load(str(args.checkpoint), map_location=args.device)
            if args.learning_rate is not None:
                runner.alg.learning_rate = args.learning_rate
                for group in runner.alg.optimizer.param_groups:
                    group["lr"] = args.learning_rate
            if args.warmstart:
                from .ppo_warmstart import initialize_actor

                summary = initialize_actor(env, runner.alg.get_policy(), args.seed)
                (args.output / "warmstart.json").write_text(json.dumps(summary, indent=2) + "\n")
                print(json.dumps(summary, indent=2), flush=True)
                runner.save(str(args.output / "model_warmstart.pt"))
            if not args.evaluate:
                runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=not args.warmstart)
                runner.save(str(args.output / "model_final.pt"))
            else:
                base = env.unwrapped
                policy = runner.get_inference_policy(device=args.device)
                base.reset(seed=args.seed)
                obs = env.get_observations()
                active = torch.ones(len(seeds), dtype=torch.bool, device=args.device)
                passed = torch.zeros_like(active)
                closest = torch.full((len(seeds),), torch.inf, device=args.device)
                highest = torch.full_like(closest, -torch.inf)
                with torch.inference_mode():
                    for _ in range(int(base.max_episode_length)):
                        state = obs["policy"]
                        relative = state[:, :6] if args.compact_observations else state[:, -6:]
                        closest = torch.where(active, torch.minimum(closest, relative[:, :3].norm(dim=1)), closest)
                        highest = torch.where(active, torch.maximum(highest, TARGET[2] - relative[:, 5]), highest)
                        obs, _, done, _ = env.step(policy(obs))
                        finished = done.bool() & active
                        passed |= finished & base.termination_manager.get_term("success")
                        active &= ~finished
                        if not active.any():
                            break
                results = passed.tolist()
                data = {"seeds": list(seeds), "successes": results,
                        "success_count": sum(results), "randomized": args.randomized, "pregrasp": args.pregrasp,
                        "compact_observations": args.compact_observations,
                        "checkpoint": str(args.checkpoint), "nearest_tool_to_cube_m": closest.tolist(),
                        "peak_cube_height_m": highest.tolist()}
                print(json.dumps(data, indent=2))
                (args.output / "evaluation.json").write_text(json.dumps(data, indent=2) + "\n")
        except InterruptedError:
            if not args.evaluate:
                runner.save(str(args.output/"model_paused.pt"))
                runner.logger.stop_logging_writer()
        finally:
            env.close()


if __name__ == "__main__":
    main()
