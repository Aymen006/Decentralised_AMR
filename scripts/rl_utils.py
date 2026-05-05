import json
import os
import random

import cv2
import torch


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(data, path):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def set_global_seeds(seed):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)


def compute_reference_path_metrics(agent_paths):
    total_path_length = 0.0
    for path in agent_paths.values():
        ordered_steps = sorted(path)
        for prev_t, curr_t in zip(ordered_steps, ordered_steps[1:]):
            prev_x, prev_y = path[prev_t]
            curr_x, curr_y = path[curr_t]
            total_path_length += ((curr_x - prev_x) ** 2 + (curr_y - prev_y) ** 2) ** 0.5
    return {"reference_total_path_length": total_path_length}


def initialize_metric_tracker(env):
    agents = env.scenario.world.agents
    initial_goal_distances = [
        torch.linalg.vector_norm(agent.state.pos[0] - agent.goal.state.pos[0]).item()
        for agent in agents
    ]
    return {
        "initial_total_goal_distance": sum(initial_goal_distances),
        "previous_total_goal_distance": sum(initial_goal_distances),
    }


def collect_env_metrics(env, step, tracker):
    scenario = env.scenario
    world = scenario.world
    agents = world.agents

    pair_collision_events = 0.0
    wall_collision_events = 0.0
    waiting_agents = 0.0
    hub_blocking_agents = 0.0
    total_goal_distance = 0.0

    for index, agent in enumerate(agents):
        distance_to_goal = torch.linalg.vector_norm(
            agent.state.pos[0] - agent.goal.state.pos[0]
        ).item()
        speed = torch.linalg.vector_norm(agent.state.vel[0]).item()
        on_goal = distance_to_goal <= agent.goal.shape.radius
        in_hub = torch.linalg.vector_norm(agent.state.pos[0]).item() <= (
            scenario.hub_radius + scenario.agent_radius
        )

        total_goal_distance += distance_to_goal
        if speed < scenario.wait_speed_threshold and not on_goal:
            waiting_agents += 1.0
            if in_hub:
                hub_blocking_agents += 1.0

        for other in agents[index + 1 :]:
            if world.get_distance(agent, other)[0].item() <= scenario.agent_collision_threshold:
                pair_collision_events += 1.0

        for landmark in world.landmarks:
            if landmark.collide and world.get_distance(agent, landmark)[0].item() <= scenario.wall_collision_threshold:
                wall_collision_events += 1.0

    goal_distance_progress = tracker["previous_total_goal_distance"] - total_goal_distance
    tracker["previous_total_goal_distance"] = total_goal_distance

    return {
        "step": step,
        "pair_collision_events": pair_collision_events,
        "wall_collision_events": wall_collision_events,
        "waiting_agents": waiting_agents,
        "hub_blocking_agents": hub_blocking_agents,
        "total_goal_distance": total_goal_distance,
        "goal_distance_progress": goal_distance_progress,
    }


def summarize_episode_metrics(
    env,
    tracker,
    trajectory_metrics,
    success,
    makespan_steps,
    reference_total_path_length,
):
    agents = env.scenario.world.agents
    completed_agents = [
        torch.linalg.vector_norm(agent.state.pos[0] - agent.goal.state.pos[0]).item()
        <= agent.goal.shape.radius
        for agent in agents
    ]
    episode_length = len(trajectory_metrics)
    total_pair_collisions = sum(step["pair_collision_events"] for step in trajectory_metrics)
    total_wall_collisions = sum(step["wall_collision_events"] for step in trajectory_metrics)
    collision_count = total_pair_collisions + total_wall_collisions
    deadlock_count = sum(
        1
        for step in trajectory_metrics
        if step["hub_blocking_agents"] > 0 and step["goal_distance_progress"] <= env.scenario.deadlock_progress_epsilon
    )
    average_waiting = (
        sum(step["waiting_agents"] for step in trajectory_metrics) / episode_length
        if episode_length
        else 0.0
    )
    average_hub_waiting = (
        sum(step["hub_blocking_agents"] for step in trajectory_metrics) / episode_length
        if episode_length
        else 0.0
    )
    distance_progress = (
        tracker["initial_total_goal_distance"] - tracker["previous_total_goal_distance"]
    )

    return {
        "all_agent_success_rate": 1.0 if all(completed_agents) else 0.0,
        "collision_count": collision_count,
        "collision_rate": collision_count / episode_length if episode_length else 0.0,
        "deadlock_count": deadlock_count,
        "deadlock_rate": deadlock_count / episode_length if episode_length else 0.0,
        "episode_length": episode_length,
        "makespan": makespan_steps,
        "average_waiting_time": average_waiting,
        "hub_waiting_time": average_hub_waiting,
        "path_inefficiency": 1.0,
        "average_distance_to_goal_progress": distance_progress / max(len(agents), 1),
        "yield_wait_events": sum(1 for step in trajectory_metrics if step["hub_blocking_agents"] > 0),
        "agents_completed": sum(completed_agents) / max(len(completed_agents), 1),
        "reference_total_path_length": reference_total_path_length,
        "success": success,
    }


def save_video(frames, video_path, fps=12):
    if not frames:
        return

    ensure_dir(os.path.dirname(video_path) or ".")
    first_frame = frames[0]
    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(
        video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    try:
        for frame in frames:
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
