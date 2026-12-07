"""Initialize the PPO actor with closed-loop demonstrations on its own state space."""
import torch
from tensordict import TensorDict

from .task import end_effector, goal_position, local_cube, open_gap


def expert_action(env):
    cube, tcp = local_cube(env), end_effector(env)
    opening = open_gap(env)
    goal = cube.new_tensor(goal_position(env)).expand_as(cube)
    aligned = (cube[:, :2] - tcp[:, :2]).norm(dim=1) < .009
    at_goal = (cube[:, :2] - goal[:, :2]).norm(dim=1) < .026
    holding = (opening > .024) & (opening < .043) & ((cube - tcp).norm(dim=1) < .025)
    transport = holding & ((cube[:, 2] > goal[:, 2] + .042) | at_goal)
    release = at_goal & (cube[:, 2] < goal[:, 2] + .012)
    closing = aligned & (tcp[:, 2] < cube[:, 2] + .009)

    point = cube.clone()
    point[:, :2] = torch.where(transport[:, None], goal[:, :2], cube[:, :2])
    height = cube[:, 2] + torch.where(aligned, .002, .075)
    height = torch.where(holding, goal[:, 2] + .078, height)
    height = torch.where(holding & at_goal, goal[:, 2] + .008, height)
    point[:, 2] = torch.where(release & ~holding, torch.maximum(tcp[:, 2], goal[:, 2] + .012), height)
    fingers = torch.where((holding | closing) & ~release, -.75, .875)
    delta = ((point - tcp) / .025).clamp(-.65, .65)
    return torch.cat((delta, fingers[:, None]), dim=1)


@torch.no_grad()
def demonstrations(env, seed, actor=None, actor_fraction=0.):
    base = env.unwrapped
    base.reset(seed=seed)
    active = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    successful = torch.zeros_like(active)
    states, actions, masks = [], [], []
    obs = env.get_observations()
    for _ in range(360):
        target = expert_action(base)
        states.append(obs["policy"].clone())
        actions.append(target)
        masks.append(active.clone())
        command = target
        if actor is not None:
            use_actor = torch.rand((base.num_envs, 1), device=base.device) < actor_fraction
            command = torch.where(use_actor, actor(obs).clamp(-1., 1.), target)
        obs, _, done, _ = env.step(command)
        finished = active & done.bool()
        successful |= finished & base.termination_manager.get_term("success")
        active &= ~finished
        if not active.any():
            break
    selected = torch.stack(masks)
    if actor is None:
        selected &= successful
    return torch.stack(states)[selected], torch.stack(actions)[selected], int(successful.sum())


def initialize_actor(env, actor, seed):
    states, targets, successful = demonstrations(env, seed)
    if not successful:
        raise RuntimeError("The IK teacher produced no complete placements in the PPO environment")
    actor.train()
    actor.update_normalization(TensorDict({"policy": states}, batch_size=[len(states)]))
    optimizer = torch.optim.Adam(actor.parameters(), lr=.001)
    weights = targets.new_tensor([1., 1., 1., .75])
    jitter = states.std(dim=0).clamp_min(.015) * .04

    def fit(epochs):
        for _ in range(epochs):
            for indices in torch.randperm(len(states), device=states.device).split(512):
                features = states[indices]
                features = features + torch.randn_like(features) * jitter
                batch = TensorDict({"policy": features}, batch_size=[len(indices)])
                loss = ((actor(batch) - targets[indices]).square() * weights).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        return float(loss.detach())

    loss = fit(85)
    mixed_results = []
    for i, fraction in enumerate((.35, .65, 1., 1., 1.), start=1):
        recovery_states, recovery_targets, count = demonstrations(env, seed + i, actor, fraction)
        states = torch.cat((states, recovery_states))
        targets = torch.cat((targets, recovery_targets))
        mixed_results.append({"actor_fraction": fraction, "successful_demonstrations": count})
        loss = fit(55)
        if fraction == 1. and count == env.unwrapped.num_envs:
            break
    env.unwrapped.reset(seed=seed)
    return {"successful_demonstrations": successful, "mixed_demonstrations": mixed_results,
            "state_action_pairs": len(targets), "final_batch_loss": loss}
