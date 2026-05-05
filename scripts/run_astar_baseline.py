import math
import os
import random
import sys
import time

import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.append(current_dir)

from priority_astar import PriorityAStar
from rl_utils import (
    collect_env_metrics,
    compute_reference_path_metrics,
    ensure_dir,
    initialize_metric_tracker,
    save_json,
    save_video,
    set_global_seeds,
    summarize_episode_metrics,
)


def solve_scenario_with_retries(planner, max_retries=150, verbose=False):
    agents = planner.engine.env.scenario.world.agents

    for attempt in range(max_retries):
        if verbose:
            print(f"\n--- Planning Attempt {attempt + 1}/{max_retries} ---")
        agent_paths = {}
        prior_paths_list = []
        agent_indices = list(range(len(agents)))
        random.shuffle(agent_indices)
        attempt_failed = False

        for idx in agent_indices:
            agent = agents[idx]
            start_x = agent.state.pos[0, 0].item()
            start_y = agent.state.pos[0, 1].item()
            goal_x = agent.goal.state.pos[0, 0].item()
            goal_y = agent.goal.state.pos[0, 1].item()

            path = planner.plan_single_agent(
                start_x,
                start_y,
                goal_x,
                goal_y,
                prior_paths_list,
                agent.name,
            )
            if path is None:
                attempt_failed = True
                break
            agent_paths[agent.name] = path
            prior_paths_list.append(path)

        if not attempt_failed:
            if verbose:
                print(f"SUCCESS! Found a valid plan on attempt {attempt + 1}.")
            return agent_paths, attempt + 1

    if verbose:
        print("FATAL: Could not find a collision-free path.")
    return None, max_retries


def simulate_planned_paths(
    env,
    agent_paths,
    save_video_flag=False,
    video_path=None,
    sleep_per_step=0.0,
):
    metrics = {
        "trajectory": [],
        "success": False,
        "makespan_steps": 0,
        "completion_rate": 0.0,
        "pair_collision_events": 0.0,
        "wall_collision_events": 0.0,
        "avg_waiting_agents": 0.0,
        "avg_hub_blocking_agents": 0.0,
    }

    vmas_steps_per_astar_tick = 3
    settle_steps = 60
    max_astar_t = max(max(path.keys()) for path in agent_paths.values())
    total_vmas_steps = max_astar_t * vmas_steps_per_astar_tick + settle_steps
    frames = []
    render_available = save_video_flag
    tracker = initialize_metric_tracker(env)
    reference_metrics = compute_reference_path_metrics(agent_paths)

    for step in range(total_vmas_steps):
        current_astar_t = step // vmas_steps_per_astar_tick
        actions = []
        all_done = True

        for agent in env.scenario.world.agents:
            path = agent_paths[agent.name]
            target_t = min(current_astar_t, max(path.keys()))
            target_x, target_y = path[target_t]
            curr_x = agent.state.pos[0, 0].item()
            curr_y = agent.state.pos[0, 1].item()
            error_x = target_x - curr_x
            error_y = target_y - curr_y
            final_target_x, final_target_y = path[max(path.keys())]
            dist_to_target = math.hypot(final_target_x - curr_x, final_target_y - curr_y)
            if dist_to_target > 0.1:
                all_done = False

            action_vec = torch.tensor([[error_x * 5.0, error_y * 5.0]], dtype=torch.float32, device="cpu")
            norm = torch.linalg.vector_norm(action_vec, dim=1)
            if norm.item() > env.scenario.u_range:
                action_vec = (action_vec / norm) * env.scenario.u_range
            actions.append(action_vec)

        if all_done and current_astar_t >= max_astar_t:
            metrics["success"] = True
            metrics["makespan_steps"] = step
            break

        env.step(actions)
        step_metrics = collect_env_metrics(env, step, tracker=tracker)
        metrics["trajectory"].append(step_metrics)
        metrics["pair_collision_events"] += step_metrics["pair_collision_events"]
        metrics["wall_collision_events"] += step_metrics["wall_collision_events"]

        if render_available:
            try:
                frame = env.render(
                    mode="rgb_array",
                    agent_index_focus=None,
                    visualize_when_rgb=True,
                )
                if isinstance(frame, list):
                    frame = frame[0]
                if frame is not None:
                    frames.append(frame)
            except Exception:
                render_available = False

        if sleep_per_step > 0:
            time.sleep(sleep_per_step)

    final_on_goal = [
        torch.linalg.vector_norm(agent.state.pos[0] - agent.goal.state.pos[0]).item()
        <= agent.goal.shape.radius
        for agent in env.scenario.world.agents
    ]
    metrics["completion_rate"] = sum(final_on_goal) / max(len(final_on_goal), 1)

    if not metrics["success"]:
        metrics["makespan_steps"] = total_vmas_steps

    episode_metrics = summarize_episode_metrics(
        env=env,
        tracker=tracker,
        trajectory_metrics=metrics["trajectory"],
        success=metrics["success"],
        makespan_steps=metrics["makespan_steps"],
        reference_total_path_length=reference_metrics["reference_total_path_length"],
    )
    metrics.update(episode_metrics)
    if metrics["trajectory"]:
        metrics["avg_waiting_agents"] = (
            sum(step["waiting_agents"] for step in metrics["trajectory"]) / len(metrics["trajectory"])
        )
        metrics["avg_hub_blocking_agents"] = (
            sum(step["hub_blocking_agents"] for step in metrics["trajectory"]) / len(metrics["trajectory"])
        )
    metrics["path_inefficiency"] = 1.0

    if render_available and video_path is not None:
        save_video(frames, video_path)

    return metrics


def run_astar_episode(
    seed=0,
    n_agents=8,
    scenario_overrides=None,
    output_dir=None,
    save_video_flag=False,
    max_retries=50,
    sleep_per_step=0.0,
    verbose=False,
):
    set_global_seeds(seed)
    planner = PriorityAStar(
        n_agents=n_agents,
        scenario_overrides=scenario_overrides,
        verbose=verbose,
        seed=seed,
    )
    plan_start = time.time()
    agent_paths, attempts_used = solve_scenario_with_retries(
        planner,
        max_retries=max_retries,
        verbose=verbose,
    )
    planning_time = time.time() - plan_start

    result = {
        "method": "P-A*",
        "seed": seed,
        "planning_attempts": attempts_used,
        "planning_time_seconds": round(planning_time, 4),
    }
    if agent_paths is None:
        result.update(
            {
                "success": False,
                "makespan_steps": None,
                "completion_rate": 0.0,
                "pair_collision_events": None,
                "wall_collision_events": None,
                "avg_waiting_agents": None,
                "avg_hub_blocking_agents": None,
                "all_agent_success_rate": 0.0,
                "collision_count": None,
                "collision_rate": None,
                "deadlock_count": None,
                "deadlock_rate": None,
                "episode_length": None,
                "makespan": None,
                "average_waiting_time": None,
                "hub_waiting_time": None,
                "path_inefficiency": None,
                "average_distance_to_goal_progress": None,
                "yield_wait_events": None,
                "agents_completed": 0.0,
                "trajectory": [],
            }
        )
        return result

    env = planner.engine.env
    video_path = None
    if save_video_flag and output_dir is not None:
        ensure_dir(output_dir)
        video_path = os.path.join(output_dir, f"priority_astar_seed_{seed}.mp4")

    sim_start = time.time()
    sim_metrics = simulate_planned_paths(
        env=env,
        agent_paths=agent_paths,
        save_video_flag=save_video_flag,
        video_path=video_path,
        sleep_per_step=sleep_per_step,
    )
    result.update(sim_metrics)
    result["simulation_time_seconds"] = round(time.time() - sim_start, 4)
    if video_path is not None:
        result["video_path"] = video_path
    return result


def run_simulation():
    results_dir = ensure_dir(os.path.join(project_root, "results"))
    metrics = run_astar_episode(
        seed=0,
        output_dir=results_dir,
        save_video_flag=True,
        max_retries=50,
        sleep_per_step=0.04,
        verbose=True,
    )
    save_json(metrics, os.path.join(results_dir, "metrics.json"))
    print("\nSimulation Complete.")
    print(f"-> Metrics saved to: {os.path.join(results_dir, 'metrics.json')}")
    if "video_path" in metrics:
        print(f"-> Video successfully saved to: {metrics['video_path']}")


if __name__ == "__main__":
    run_simulation()
