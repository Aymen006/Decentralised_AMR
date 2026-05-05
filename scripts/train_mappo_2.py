import argparse
import json
import os
import sys
import time

os.environ.setdefault("PYGLET_HEADLESS", "True")

import torch
from PIL import Image

try:
    import pyglet

    pyglet.options["headless"] = True
except Exception:
    pyglet = None
from tensordict import unravel_key
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torchrl.collectors import SyncDataCollector
from torchrl.data import TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import Transform
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.modules.models.multiagent import MultiAgentMLP
from torchrl.objectives import ClipPPOLoss, ValueEstimators

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from warehouse import Scenario


def swap_last(source, dest):
    source = unravel_key(source)
    dest = unravel_key(dest)
    if isinstance(source, str):
        return dest if isinstance(dest, str) else dest[-1]
    if isinstance(dest, str):
        return source[:-1] + (dest,)
    return source[:-1] + (dest[-1],)


class DoneTransform(Transform):
    def __init__(self, reward_key, done_keys):
        super().__init__()
        self.reward_key = reward_key
        self.done_keys = done_keys

    def forward(self, tensordict):
        for done_key in self.done_keys:
            new_name = swap_last(self.reward_key, done_key)
            tensordict.set(
                ("next", new_name),
                tensordict.get(("next", done_key))
                .unsqueeze(-1)
                .expand(tensordict.get(("next", self.reward_key)).shape),
            )
        return tensordict


def build_parser():
    parser = argparse.ArgumentParser(
        description="MAPPO training for the custom VMAS warehouse hub scenario."
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-agents", type=int, default=4)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--frames-per-batch", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--minibatch-size", type=int, default=400)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lmbda", type=float, default=0.9)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--entropy-coeff", type=float, default=1e-2)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--shared-params", action="store_true")
    parser.add_argument("--goal-mode", choices=["next", "opposite"], default="next")
    parser.add_argument("--road-length", type=float, default=1.85)
    parser.add_argument("--road-width", type=float, default=0.4)
    parser.add_argument("--hub-radius", type=float, default=0.65)
    parser.add_argument("--agent-collision-penalty", type=float, default=-0.1)
    parser.add_argument("--final-reward", type=float, default=0.01)
    parser.add_argument("--checkpoint-interval", type=int, default=30)
    parser.add_argument("--evaluation-episodes", type=int, default=1)
    parser.add_argument("--render-fps", type=int, default=10)
    parser.add_argument("--output-dir", default=os.path.join(current_dir, "checkpoints"))
    return parser


def render_frame_callback(env, _td):
    if not hasattr(env, "frames"):
        env.frames = []
    try:
        env.frames.append(env.render(mode="rgb_array", agent_index_focus=None))
    except Exception:
        if not hasattr(env, "render_failed"):
            env.render_failed = True


def save_video(frames, video_path, fps):
    if not frames:
        return
    duration_ms = max(1, int(1000 / max(1, fps)))
    pil_frames = [Image.fromarray(frame) for frame in frames]
    pil_frames[0].save(
        video_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )


def build_run_dir(output_dir, n_agents, iteration):
    run_dir = os.path.join(output_dir, f"{n_agents}_agent_{iteration}iteration")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def evaluate_and_checkpoint(
    iteration,
    args,
    policy,
    optimizer,
    loss_module,
    scenario_kwargs,
):
    run_dir = build_run_dir(args.output_dir, args.n_agents, iteration)

    torch.save(
        {
            "iteration": iteration,
            "args": vars(args),
            "scenario_kwargs": scenario_kwargs,
            "policy_state_dict": policy.state_dict(),
            "critic_state_dict": loss_module.critic_network.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        os.path.join(run_dir, "checkpoint.pt"),
    )

    eval_env = VmasEnv(
        scenario=Scenario(),
        num_envs=args.evaluation_episodes,
        continuous_actions=True,
        max_steps=args.max_steps,
        device=args.device,
        seed=args.seed,
        **scenario_kwargs,
    )

    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        eval_env.frames = []
        rollouts = eval_env.rollout(
            max_steps=args.max_steps,
            policy=policy,
            callback=render_frame_callback,
            auto_cast_to_device=True,
            break_when_any_done=False,
        )

    rewards = rollouts.get(("next", "agents", "reward"))
    collision_penalty = rollouts.get(("next", "agents", "info", "agent_collision_rew"))
    final_goal_relative = rollouts.get(("next", "agents", "observation"))[:, -1, :, 4:6]
    final_goal_distance = torch.linalg.vector_norm(final_goal_relative, dim=-1)
    goal_radius = eval_env.scenario.agent_radius / 2.0

    per_episode_reward = rewards.sum(dim=(1, 2, 3))
    collision_events = (collision_penalty < 0).sum(dim=(1, 2, 3)).float()
    success_per_episode = (final_goal_distance < goal_radius).all(dim=-1)

    metrics = {
        "iteration": iteration,
        "mean_episode_reward": per_episode_reward.mean().item(),
        "success_rate": success_per_episode.float().mean().item(),
        "mean_collision_events": collision_events.mean().item(),
        "evaluation_episodes": args.evaluation_episodes,
        "goal_radius": goal_radius,
        "render_failed": bool(getattr(eval_env, "render_failed", False)),
    }

    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_video(
        eval_env.frames,
        os.path.join(run_dir, "evaluation.gif"),
        fps=args.render_fps,
    )
    if metrics["render_failed"]:
        with open(os.path.join(run_dir, "render_status.txt"), "w", encoding="utf-8") as f:
            f.write(
                "Rendering failed in this runtime. "
                "VMAS/pyglet could not create frames on the current machine.\n"
            )
    eval_env.close()
    return metrics


def main():
    args = build_parser().parse_args()

    if args.frames_per_batch is None:
        args.frames_per_batch = args.num_envs * args.max_steps

    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    scenario_kwargs = {
        "n_agents": args.n_agents,
        "goal_mode": args.goal_mode,
        "road_length": args.road_length,
        "road_width": args.road_width,
        "hub_radius": args.hub_radius,
        "agent_collision_penalty": args.agent_collision_penalty,
        "final_reward": args.final_reward,
    }

    env = VmasEnv(
        scenario=Scenario(),
        num_envs=args.num_envs,
        continuous_actions=True,
        max_steps=args.max_steps,
        device=args.device,
        seed=args.seed,
        **scenario_kwargs,
    )

    obs_dim = env.observation_spec["agents", "observation"].shape[-1]
    action_dim = env.full_action_spec_unbatched[("agents", "action")].shape[-1]

    actor_net = nn.Sequential(
        MultiAgentMLP(
            n_agent_inputs=obs_dim,
            n_agent_outputs=2 * action_dim,
            n_agents=env.n_agents,
            centralised=False,
            share_params=args.shared_params,
            device=args.device,
            depth=2,
            num_cells=256,
            activation_class=nn.Tanh,
        ),
        NormalParamExtractor(),
    )
    policy_module = TensorDictModule(
        actor_net,
        in_keys=[("agents", "observation")],
        out_keys=[("agents", "loc"), ("agents", "scale")],
    )
    policy = ProbabilisticActor(
        module=policy_module,
        spec=env.full_action_spec_unbatched,
        in_keys=[("agents", "loc"), ("agents", "scale")],
        out_keys=[env.action_key],
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low": env.full_action_spec_unbatched[("agents", "action")].space.low,
            "high": env.full_action_spec_unbatched[("agents", "action")].space.high,
        },
        return_log_prob=True,
    )

    critic_net = MultiAgentMLP(
        n_agent_inputs=obs_dim,
        n_agent_outputs=1,
        n_agents=env.n_agents,
        centralised=True,
        share_params=args.shared_params,
        device=args.device,
        depth=2,
        num_cells=256,
        activation_class=nn.Tanh,
    )
    value_module = ValueOperator(
        module=critic_net,
        in_keys=[("agents", "observation")],
    )

    collector = SyncDataCollector(
        env,
        policy,
        device=args.device,
        storing_device=args.device,
        frames_per_batch=args.frames_per_batch,
        total_frames=args.frames_per_batch * args.iterations,
        postproc=DoneTransform(reward_key=env.reward_key, done_keys=env.done_keys),
    )

    replay_buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(args.frames_per_batch, device=args.device),
        sampler=SamplerWithoutReplacement(),
        batch_size=args.minibatch_size,
    )

    loss_module = ClipPPOLoss(
        actor_network=policy,
        critic_network=value_module,
        clip_epsilon=args.clip_epsilon,
        entropy_coeff=args.entropy_coeff,
        normalize_advantage=False,
    )
    loss_module.set_keys(
        reward=env.reward_key,
        action=env.action_key,
        done=("agents", "done"),
        terminated=("agents", "terminated"),
    )
    loss_module.make_value_estimator(
        ValueEstimators.GAE,
        gamma=args.gamma,
        lmbda=args.lmbda,
    )

    optimizer = torch.optim.Adam(loss_module.parameters(), lr=args.lr)

    print("Initializing MAPPO for the warehouse hub scenario")
    print(
        f"obs_dim={obs_dim}, action_dim={action_dim}, n_agents={env.n_agents}, "
        f"shared_params={args.shared_params}, frames_per_batch={args.frames_per_batch}"
    )

    total_frames = 0
    sampling_start = time.time()
    for iteration, tensordict_data in enumerate(collector, start=1):
        sampling_time = time.time() - sampling_start

        with torch.no_grad():
            loss_module.value_estimator(
                tensordict_data,
                params=loss_module.critic_network_params,
                target_params=loss_module.target_critic_network_params,
            )

        current_frames = tensordict_data.numel()
        total_frames += current_frames

        replay_buffer.empty()
        replay_buffer.extend(tensordict_data.reshape(-1))

        training_start = time.time()
        loss_summaries = []
        for _ in range(args.num_epochs):
            for _ in range(args.frames_per_batch // args.minibatch_size):
                subdata = replay_buffer.sample()
                loss_vals = loss_module(subdata)
                loss_value = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )
                loss_value.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    loss_module.parameters(),
                    args.max_grad_norm,
                )
                optimizer.step()
                optimizer.zero_grad()

                loss_summaries.append(
                    (
                        loss_vals["loss_objective"].item(),
                        loss_vals["loss_critic"].item(),
                        loss_vals["loss_entropy"].item(),
                        float(grad_norm),
                    )
                )

        collector.update_policy_weights_()
        training_time = time.time() - training_start

        rewards = tensordict_data.get(("next", "agents", "reward"))
        done = tensordict_data.get(("next", "done"))
        mean_reward = rewards.mean().item()
        reward_std = rewards.std().item()
        done_rate = done.float().mean().item()

        mean_obj = sum(item[0] for item in loss_summaries) / len(loss_summaries)
        mean_critic = sum(item[1] for item in loss_summaries) / len(loss_summaries)
        mean_entropy = sum(item[2] for item in loss_summaries) / len(loss_summaries)
        mean_grad = sum(item[3] for item in loss_summaries) / len(loss_summaries)

        print(
            f"Iter {iteration:03d}/{args.iterations} | "
            f"reward {mean_reward:+.4f} +/- {reward_std:.4f} | "
            f"done {done_rate:.3f} | "
            f"loss(obj={mean_obj:+.4f}, critic={mean_critic:+.4f}, ent={mean_entropy:+.4f}) | "
            f"grad {mean_grad:.3f} | "
            f"sample {sampling_time:.2f}s | train {training_time:.2f}s | "
            f"frames {total_frames}"
        )

        if iteration % args.checkpoint_interval == 0:
            eval_metrics = evaluate_and_checkpoint(
                iteration=iteration,
                args=args,
                policy=policy,
                optimizer=optimizer,
                loss_module=loss_module,
                scenario_kwargs=scenario_kwargs,
            )
            print(
                f"Saved checkpoint/eval at iter {iteration}: "
                f"success={eval_metrics['success_rate']:.3f}, "
                f"episode_reward={eval_metrics['mean_episode_reward']:.3f}, "
                f"collisions={eval_metrics['mean_collision_events']:.3f}"
            )

        if iteration >= args.iterations:
            break
        sampling_start = time.time()

    collector.shutdown()
    if not env.is_closed:
        env.close()


if __name__ == "__main__":
    main()
