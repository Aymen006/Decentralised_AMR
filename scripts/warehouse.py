#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
import copy
import math
import typing
from typing import List

import torch

from vmas import render_interactively
from vmas.simulator.controllers.velocity_controller import VelocityController
from vmas.simulator.core import Agent, Box, Landmark, Line, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color, ScenarioUtils, TorchUtils
from vmas.simulator.sensors import Lidar

if typing.TYPE_CHECKING:
    from vmas.simulator.rendering import Geom


OBS_SCHEMA_VERSION = 2


class Scenario(BaseScenario):
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        # Scenario settings are split into:
        # 1. geometry and curriculum controls
        # 2. reward shaping terms
        # 3. traffic and deadlock thresholds
        self.u_range = kwargs.pop("u_range", 0.5)
        self.a_range = kwargs.pop("a_range", 1)
        self.obs_noise = kwargs.pop("obs_noise", 0)
        self.box_agents = kwargs.pop("box_agents", False)
        self.linear_friction = kwargs.pop("linear_friction", 0.1)
        self.min_input_norm = kwargs.pop("min_input_norm", 0.08)
        self.comms_range = kwargs.pop("comms_range", 5)
        self.shared_rew = kwargs.pop("shared_rew", True)
        
        self.n_agents = kwargs.pop("n_agents", 8)
        self.map_branches = kwargs.pop("map_branches", 8)
        self.road_width = kwargs.pop("road_width", 0.4)
        self.road_length = kwargs.pop("road_length", 2.0)
        self.hub_radius = kwargs.pop("hub_radius", 0.6)
        self.scenario_stage = kwargs.pop("scenario_stage", "default")
        self.geometry_id = kwargs.pop("geometry_id", None)
        self.start_distance_mode = kwargs.pop("start_distance_mode", "uniform")
        self.start_distance_spread = kwargs.pop("start_distance_spread", 0.0)
        self.priority_mode = kwargs.pop("priority_mode", "random")
        self.randomize_active_branches = kwargs.pop("randomize_active_branches", False)

        self.pos_shaping_factor = kwargs.pop("pos_shaping_factor", 1)
        self.final_reward = kwargs.pop("final_reward", 5.0)
        self.progress_reward_scale = kwargs.pop("progress_reward_scale", 0.8)
        self.completion_reward = kwargs.pop("completion_reward", 8.0)
        self.team_completion_reward = kwargs.pop("team_completion_reward", 3.0)
        self.goal_hold_reward = kwargs.pop("goal_hold_reward", 0.15)
        self.goal_slowdown_radius = kwargs.pop("goal_slowdown_radius", 0.45)
        self.goal_speed_cap_scale = kwargs.pop("goal_speed_cap_scale", 0.35)
        self.near_goal_speed_penalty_scale = kwargs.pop("near_goal_speed_penalty_scale", -0.05)
        self.on_goal_speed_penalty_scale = kwargs.pop("on_goal_speed_penalty_scale", -0.15)
        self.step_penalty = kwargs.pop("step_penalty", 0.003)
        self.hub_stall_penalty = kwargs.pop("hub_stall_penalty", -0.02)
        self.hub_entry_reward = kwargs.pop("hub_entry_reward", 0.05)
        self.hub_exit_reward = kwargs.pop("hub_exit_reward", 0.2)
        self.wrong_road_penalty = kwargs.pop("wrong_road_penalty", -0.08)
        self.return_to_hub_reward_scale = kwargs.pop("return_to_hub_reward_scale", 0.08)
        self.conflict_separation_reward_scale = kwargs.pop("conflict_separation_reward_scale", 0.1)
        self.stuck_conflict_penalty = kwargs.pop("stuck_conflict_penalty", -0.12)

        self.agent_collision_penalty = kwargs.pop("agent_collision_penalty", -0.25)
        self.wall_collision_penalty = kwargs.pop("wall_collision_penalty", -0.25)
        self.agent_collision_threshold = kwargs.pop("agent_collision_threshold", 0.03)
        self.wall_collision_threshold = kwargs.pop("wall_collision_threshold", 0.02)
        self.wait_speed_threshold = kwargs.pop("wait_speed_threshold", 0.05)
        self.conflict_distance_threshold = kwargs.pop("conflict_distance_threshold", 0.45)
        self.deadlock_progress_epsilon = kwargs.pop("deadlock_progress_epsilon", 0.02)
        self.deadlock_patience_steps = kwargs.pop("deadlock_patience_steps", 8)

        ScenarioUtils.check_kwargs_consumed(kwargs)

        self.viewer_zoom = 1.0
        self.obs_schema_version = OBS_SCHEMA_VERSION
        controller_params = [2, 6, 0.002]
        self.f_range = self.a_range + self.linear_friction
        self.lidar_num_rays = 16
        self.observation_layout = {
            "self_pos": slice(0, 2),
            "self_vel": slice(2, 4),
            "goal_delta": slice(4, 6),
            "goal_distance": slice(6, 7),
            "nearest_agent_rel_pos": slice(7, 9),
            "nearest_agent_rel_vel": slice(9, 11),
            "hub_occupied": slice(11, 12),
            "hub_distance": slice(12, 13),
            "lidar": slice(13, 13 + self.lidar_num_rays),
            "agent_role": slice(13 + self.lidar_num_rays, 14 + self.lidar_num_rays),
            "priority_scalar": slice(14 + self.lidar_num_rays, 15 + self.lidar_num_rays),
        }

        world = World(
            batch_dim,
            device,
            drag=0,
            dt=0.1,
            linear_friction=self.linear_friction,
            substeps=16 if self.box_agents else 5,
            collision_force=10000 if self.box_agents else 500,
        )

        self.agent_radius = 0.16
        self.agent_box_length = 0.32
        self.agent_box_width = 0.24
        self.min_collision_distance = 0.005

        self.colors = [
            (0.8, 0.2, 0.2),  # Red
            (0.2, 0.8, 0.2),  # Green
            (0.2, 0.2, 0.8),  # Blue
            (0.5, 0.5, 0.5),  # Gray
            (0.8, 0.8, 0.2),  # Yellow
            (0.8, 0.2, 0.8),  # Purple
            (0.2, 0.8, 0.8),  # Cyan
            (0.9, 0.5, 0.1),  # Orange
        ]

        for i in range(self.n_agents):
            agent = Agent(
                name=f"agent_{i}",
                rotatable=False,
                linear_friction=self.linear_friction,
                shape=(
                    Sphere(radius=self.agent_radius)
                    if not self.box_agents
                    else Box(length=self.agent_box_length, width=self.agent_box_width)
                ),
                u_range=self.u_range,
                f_range=self.f_range,
                render_action=True,
                color=self.colors[i],
            )
            agent.controller = VelocityController(
                agent, world, controller_params, "standard"
            )
            goal = Landmark(
                name=f"goal_{i}",
                collide=False,
                shape=Sphere(radius=self.agent_radius / 2),
                color=self.colors[i],
            )
            agent.goal = goal
            lidar = Lidar(
                world,
                n_rays=self.lidar_num_rays,
                max_range=1.5,
                entity_filter=lambda e: getattr(e, "collide", True) # Detects walls and other agents
            )
            agent.add_sensor(lidar)
            agent.pos_rew = torch.zeros(batch_dim, device=device)
            agent.agent_collision_rew = agent.pos_rew.clone()
            agent.wall_collision_rew = agent.pos_rew.clone()
            agent.progress_rew = agent.pos_rew.clone()
            agent.arrival_rew = agent.pos_rew.clone()
            agent.goal_hold_rew = agent.pos_rew.clone()
            agent.goal_speed_rew = agent.pos_rew.clone()
            agent.step_penalty_rew = agent.pos_rew.clone()
            agent.hub_stall_rew = agent.pos_rew.clone()
            agent.hub_entry_rew = agent.pos_rew.clone()
            agent.hub_exit_rew = agent.pos_rew.clone()
            agent.wrong_road_rew = agent.pos_rew.clone()
            agent.separation_rew = agent.pos_rew.clone()
            agent.stuck_conflict_rew = agent.pos_rew.clone()
            agent.team_rew = agent.pos_rew.clone()
            agent.priority_scalar = torch.zeros(batch_dim, 1, device=device)
            world.add_agent(agent)
            world.add_landmark(goal)

        self.spawn_map(world)

        self.pos_rew = torch.zeros(batch_dim, device=device)
        self.final_rew = self.pos_rew.clone()

        return world

    def reset_world_at(self, env_index: int = None):
        if env_index is None:
            batch_size = self.world.batch_dim
            goal_indices = torch.zeros((batch_size, self.n_agents), dtype=torch.long, device=self.world.device)
            valid = torch.zeros(batch_size, dtype=torch.bool, device=self.world.device)
            
            while not valid.all():
                invalid_idx = (~valid).nonzero(as_tuple=True)[0]
                num_invalid = invalid_idx.shape[0]
                new_perms = torch.argsort(torch.rand(num_invalid, self.n_agents, device=self.world.device), dim=1)
                fixed_points = new_perms == torch.arange(self.n_agents, device=self.world.device)
                is_valid = ~fixed_points.any(dim=1)
                goal_indices[invalid_idx[is_valid]] = new_perms[is_valid]
                valid[invalid_idx] = is_valid
        else:
            while True:
                p = torch.randperm(self.n_agents, device=self.world.device)
                if not torch.any(p == torch.arange(self.n_agents, device=self.world.device)):
                    goal_indices = p
                    break

        road_angles_tensor = torch.tensor(self.road_angles, dtype=torch.float32, device=self.world.device)
        goal_dist = self.hub_radius + self.road_length - self.goal_dist_from_wall
        start_positions = []
        goal_positions = []
        goal_assignment = []
        self.active_branch_indices = self._select_active_branch_indices()
        start_distances = self._sample_start_distances()
        priority_values = self._sample_priority_values(env_index)

        for i, agent in enumerate(self.world.agents):
            agent.controller.reset(env_index)

            branch_idx = self.active_branch_indices[i]
            theta = self.road_angles[branch_idx]
            start_dist = start_distances[i]
            start_pos = [start_dist * math.cos(theta), start_dist * math.sin(theta)]
            start_positions.append([float(start_pos[0]), float(start_pos[1])])
            if env_index is None:
                agent.priority_scalar = priority_values[:, i].unsqueeze(-1)
            else:
                agent.priority_scalar[env_index] = priority_values[i]
            agent.set_pos(
                torch.tensor(start_pos, dtype=torch.float32, device=self.world.device),
                batch_index=env_index,
            )

            if env_index is None:
                g_idx = goal_indices[:, i]
                first_g_idx = int(g_idx[0].item())
                goal_assignment.append(first_g_idx)
                mapped_goal_idx = torch.tensor(
                    self.active_branch_indices,
                    dtype=torch.long,
                    device=self.world.device,
                )[g_idx]
                g_theta = road_angles_tensor[mapped_goal_idx]
                g_pos_x = goal_dist * torch.cos(g_theta)
                g_pos_y = goal_dist * torch.sin(g_theta)
                g_pos = torch.stack([g_pos_x, g_pos_y], dim=-1)
                goal_positions.append([float(g_pos[0, 0].item()), float(g_pos[0, 1].item())])
                agent.goal.set_pos(g_pos, batch_index=env_index)
            else:
                g_idx = goal_indices[i]
                g_theta = self.road_angles[self.active_branch_indices[g_idx]]
                g_pos = [goal_dist * math.cos(g_theta), goal_dist * math.sin(g_theta)]
                goal_assignment.append(int(g_idx.item() if torch.is_tensor(g_idx) else g_idx))
                goal_positions.append([float(g_pos[0]), float(g_pos[1])])
                agent.goal.set_pos(
                    torch.tensor(g_pos, dtype=torch.float32, device=self.world.device),
                    batch_index=env_index,
                )

        for agent in self.world.agents:
            if env_index is None:
                agent.shaping = (
                    torch.linalg.vector_norm(
                        agent.state.pos - agent.goal.state.pos, dim=1
                    )
                    * self.pos_shaping_factor
                )
            else:
                agent.shaping[env_index] = (
                    torch.linalg.vector_norm(
                        agent.state.pos[env_index] - agent.goal.state.pos[env_index]
                    )
                    * self.pos_shaping_factor
                )
            if env_index is None:
                agent.has_reached_goal = torch.zeros(
                    self.world.batch_dim,
                    dtype=torch.bool,
                    device=self.world.device,
                )
                agent.has_entered_hub = torch.zeros(
                    self.world.batch_dim,
                    dtype=torch.bool,
                    device=self.world.device,
                )
                agent.has_cleared_hub = torch.zeros(
                    self.world.batch_dim,
                    dtype=torch.bool,
                    device=self.world.device,
                )
                agent.prev_min_peer_distance = torch.full(
                    (self.world.batch_dim,),
                    self.conflict_distance_threshold,
                    device=self.world.device,
                )
                agent.prev_hub_distance = torch.linalg.vector_norm(
                    agent.state.pos,
                    dim=-1,
                ).detach().clone()
            else:
                agent.has_reached_goal[env_index] = False
                agent.has_entered_hub[env_index] = False
                agent.has_cleared_hub[env_index] = False
                agent.prev_min_peer_distance[env_index] = self.conflict_distance_threshold
                agent.prev_hub_distance[env_index] = torch.linalg.vector_norm(
                    agent.state.pos[env_index],
                    dim=-1,
                )

        self.reset_map(env_index)
        self.current_episode_metadata = {
            "scenario_stage": self.scenario_stage,
            "geometry_id": self.geometry_id or self._default_geometry_id(),
            "active_branch_indices": copy.deepcopy(self.active_branch_indices),
            "start_positions": start_positions,
            "goal_positions": goal_positions,
            "goal_assignment": goal_assignment,
            "priority_values": [
                float(value.item()) for value in (
                    priority_values[0] if env_index is None else priority_values
                )
            ],
        }

        if env_index is None:
            self.reached_goal = torch.full(
                (self.world.batch_dim,), False, device=self.world.device
            )
            self.completed_agent_count = torch.zeros(
                self.world.batch_dim, dtype=torch.float32, device=self.world.device
            )
        else:
            self.reached_goal[env_index] = False
            self.completed_agent_count[env_index] = 0.0

    def process_action(self, agent: Agent):
        agent.action.u = TorchUtils.clamp_with_norm(agent.action.u, self.u_range)
        goal_distance = torch.linalg.vector_norm(
            agent.state.pos - agent.goal.state.pos,
            dim=-1,
        )
        near_goal_scale = torch.ones_like(goal_distance)
        if self.goal_slowdown_radius > 1e-6:
            near_goal_mask = goal_distance < self.goal_slowdown_radius
            scaled = (goal_distance / self.goal_slowdown_radius).clamp(
                min=self.goal_speed_cap_scale,
                max=1.0,
            )
            near_goal_scale = torch.where(near_goal_mask, scaled, near_goal_scale)
        agent.action.u = agent.action.u * near_goal_scale.unsqueeze(-1)
        action_norm = torch.linalg.vector_norm(agent.action.u, dim=1)
        agent.action.u[action_norm < self.min_input_norm] = 0
        agent.vel_action = agent.action.u.clone()
        vel_is_zero = torch.linalg.vector_norm(agent.action.u, dim=1) < 1e-3
        agent.controller.reset(vel_is_zero)
        agent.controller.process_force()

    def reward(self, agent: Agent):
        is_first = agent == self.world.agents[0]

        # Calculate states for all agents only once per time step to save CPU
        if is_first:
            completed_agents = []
            peer_distances = []
            peer_conflicts = []
            for a in self.world.agents:
                # 1. Distance to goal
                a.distance_to_goal = torch.linalg.vector_norm(
                    a.state.pos - a.goal.state.pos,
                    dim=-1,
                )
                
                # Check if THIS specific agent reached its goal
                a.on_goal = a.distance_to_goal < a.goal.shape.radius

                # 2. Distance Shaping (The "breadcrumb trail" to the goal)
                pos_shaping = a.distance_to_goal * self.pos_shaping_factor
                a.pos_rew = (
                    (a.shaping - pos_shaping)
                    if self.pos_shaping_factor != 0
                    else -a.distance_to_goal * 0.01 
                )
                a.shaping = pos_shaping

                # 3. Deadlock-aware shaping terms
                a.progress_rew = a.pos_rew * self.progress_reward_scale
                speed = torch.linalg.vector_norm(a.state.vel, dim=-1)
                in_hub = torch.linalg.vector_norm(a.state.pos, dim=-1) <= (
                    self.hub_radius + self.agent_radius
                )
                a.step_penalty_rew = torch.full(
                    (self.world.batch_dim,),
                    -self.step_penalty,
                    device=self.world.device,
                )
                a.hub_stall_rew = (
                    in_hub
                    & (speed < self.wait_speed_threshold)
                    & (~a.on_goal)
                ).float() * self.hub_stall_penalty
                newly_entered_hub = in_hub & (~a.has_entered_hub)
                a.has_entered_hub = a.has_entered_hub | in_hub
                a.hub_entry_rew = newly_entered_hub.float() * self.hub_entry_reward

                goal_alignment = (
                    (a.state.pos * a.goal.state.pos).sum(dim=-1)
                    > 0
                )
                hub_distance = torch.linalg.vector_norm(a.state.pos, dim=-1)
                newly_cleared_hub = (
                    a.has_entered_hub
                    & (~in_hub)
                    & goal_alignment
                    & (~a.has_cleared_hub)
                )
                a.has_cleared_hub = a.has_cleared_hub | newly_cleared_hub
                a.hub_exit_rew = newly_cleared_hub.float() * self.hub_exit_reward
                wrong_branch = (~in_hub) & (~a.on_goal) & (~goal_alignment)
                hub_return_progress = (a.prev_hub_distance - hub_distance).clamp_min(0.0)
                a.wrong_road_rew = (
                    wrong_branch.float() * self.wrong_road_penalty
                    + wrong_branch.float() * hub_return_progress * self.return_to_hub_reward_scale
                )
                a.prev_hub_distance = hub_distance.detach().clone()

                other_dists = []
                for other in self.world.agents:
                    if other is a:
                        continue
                    other_dists.append(self.world.get_distance(a, other))
                min_peer_distance = torch.stack(other_dists, dim=-1).min(dim=-1).values
                peer_distances.append(min_peer_distance)
                in_conflict = in_hub & (min_peer_distance < self.conflict_distance_threshold)
                peer_conflicts.append(in_conflict)
                distance_gain = (min_peer_distance - a.prev_min_peer_distance).clamp_min(0.0)
                a.separation_rew = (
                    in_conflict.float()
                    * distance_gain
                    * self.conflict_separation_reward_scale
                )
                a.stuck_conflict_rew = (
                    in_conflict
                    & (speed < self.wait_speed_threshold)
                ).float() * self.stuck_conflict_penalty
                a.prev_min_peer_distance = min_peer_distance.detach().clone()

                if not hasattr(a, "has_reached_goal"):
                    a.has_reached_goal = torch.zeros(
                        self.world.batch_dim,
                        dtype=torch.bool,
                        device=self.world.device,
                    )
                newly_reached = a.on_goal & (~a.has_reached_goal)
                a.has_reached_goal = a.has_reached_goal | a.on_goal
                a.arrival_rew = newly_reached.float() * self.completion_reward
                a.goal_hold_rew = a.on_goal.float() * self.goal_hold_reward
                near_goal = a.distance_to_goal < self.goal_slowdown_radius
                a.goal_speed_rew = (
                    near_goal.float() * speed * self.near_goal_speed_penalty_scale
                    + a.on_goal.float() * speed * self.on_goal_speed_penalty_scale
                )
                completed_agents.append(a.has_reached_goal.float())

            completed_count = torch.stack(completed_agents, dim=-1).sum(dim=-1)
            newly_completed = (completed_count - self.completed_agent_count).clamp_min(0.0)
            self.completed_agent_count = torch.maximum(
                self.completed_agent_count,
                completed_count,
            )
            self.final_rew = newly_completed * self.team_completion_reward
            all_on_goal = torch.stack(
                [a.on_goal for a in self.world.agents],
                dim=-1,
            ).all(dim=-1)
            just_solved = all_on_goal & (~self.reached_goal)
            self.reached_goal = self.reached_goal | all_on_goal
            self.pos_rew = just_solved.float() * self.final_reward

            for a in self.world.agents:
                a.team_rew = self.final_rew + self.pos_rew

        # 4. Agent-to-Agent Collision Penalty (The "Stick")
        agent_collision_rew = torch.zeros(self.world.batch_dim, device=self.world.device)
        for a in self.world.agents:
            if a != agent:
                agent_collision_rew[
                    self.world.get_distance(agent, a) <= self.agent_collision_threshold
                ] += self.agent_collision_penalty
        agent.agent_collision_rew = agent_collision_rew

        # 5. NEW: Wall Collision Penalty
        # Without this, the neural network learns to "grind" against the walls to slide to the goal
        wall_collision_rew = torch.zeros(self.world.batch_dim, device=self.world.device)
        for landmark in self.world.landmarks:
            if landmark.collide:
                # get_distance returns the distance between outer edges. <= 0.01 means touching.
                wall_collision_rew[
                    self.world.get_distance(agent, landmark) <= self.wall_collision_threshold
                ] += self.wall_collision_penalty
        agent.wall_collision_rew = wall_collision_rew

        return (
            agent.progress_rew
            + agent.arrival_rew
            + agent.goal_hold_rew
            + agent.goal_speed_rew
            + agent.step_penalty_rew
            + agent.hub_stall_rew
            + agent.hub_entry_rew
            + agent.hub_exit_rew
            + agent.wrong_road_rew
            + agent.separation_rew
            + agent.stuck_conflict_rew
            + agent.agent_collision_rew
            + agent.wall_collision_rew
            + agent.team_rew
        )

    def done(self):
        goal_reached = [
            torch.linalg.vector_norm(
                agent.state.pos - agent.goal.state.pos,
                dim=-1,
            )
            < agent.goal.shape.radius
            for agent in self.world.agents
        ]
        return torch.stack(goal_reached, dim=-1).all(dim=-1)

    def observation(self, agent: Agent):
        nearest_rel_pos, nearest_rel_vel = self._get_nearest_agent_features(agent)
        hub_occupied = self._get_hub_occupied_feature(agent)
        hub_distance = torch.linalg.vector_norm(agent.state.pos, dim=-1, keepdim=True)
        observations = [
            agent.state.pos,
            agent.state.vel,
            agent.state.pos - agent.goal.state.pos,
            torch.linalg.vector_norm(
                agent.state.pos - agent.goal.state.pos,
                dim=-1,
            ).unsqueeze(-1),
            nearest_rel_pos,
            nearest_rel_vel,
            hub_occupied,
            hub_distance,
            agent.sensors[0].measure(),
            self._get_agent_role_feature(agent),
            agent.priority_scalar,
        ]

        if self.obs_noise > 0:
            for i, obs in enumerate(observations):
                noise = torch.zeros(*obs.shape, device=self.world.device,).uniform_(
                    -self.obs_noise,
                    self.obs_noise,
                )
                observations[i] = obs + noise
        return torch.cat(observations, dim=-1)

    def _get_nearest_agent_features(self, agent: Agent):
        other_agents = [other for other in self.world.agents if other is not agent]
        if not other_agents:
            zeros = torch.zeros(self.world.batch_dim, 2, device=self.world.device)
            return zeros, zeros

        rel_positions = torch.stack(
            [other.state.pos - agent.state.pos for other in other_agents],
            dim=-2,
        )
        distances = torch.linalg.vector_norm(rel_positions, dim=-1)
        nearest_indices = distances.argmin(dim=-1, keepdim=True)
        nearest_rel_pos = rel_positions.gather(
            dim=-2,
            index=nearest_indices.unsqueeze(-1).expand(-1, -1, 2),
        ).squeeze(-2)
        rel_velocities = torch.stack(
            [other.state.vel - agent.state.vel for other in other_agents],
            dim=-2,
        )
        nearest_rel_vel = rel_velocities.gather(
            dim=-2,
            index=nearest_indices.unsqueeze(-1).expand(-1, -1, 2),
        ).squeeze(-2)
        return nearest_rel_pos, nearest_rel_vel

    def _get_hub_occupied_feature(self, agent: Agent):
        hub_boundary = self.hub_radius + self.agent_radius
        occupancy = torch.zeros(
            self.world.batch_dim,
            1,
            dtype=torch.float32,
            device=self.world.device,
        )
        for other in self.world.agents:
            if other is agent:
                continue
            other_in_hub = (
                torch.linalg.vector_norm(other.state.pos, dim=-1, keepdim=True)
                <= hub_boundary
            )
            occupancy = torch.maximum(occupancy, other_in_hub.float())
        return occupancy

    def _get_agent_role_feature(self, agent: Agent):
        if self.n_agents <= 1:
            value = 0.0
        else:
            agent_index = int(agent.name.split("_")[-1])
            value = agent_index / float(self.n_agents - 1)
        return torch.full(
            (self.world.batch_dim, 1),
            value,
            dtype=torch.float32,
            device=self.world.device,
        )

    def _sample_priority_values(self, env_index: int = None):
        if self.n_agents <= 1:
            if env_index is None:
                return torch.zeros((self.world.batch_dim, self.n_agents), device=self.world.device)
            return torch.zeros((self.n_agents, 1), device=self.world.device)

        scale = float(self.n_agents - 1)
        if self.priority_mode == "fixed":
            fixed = torch.arange(
                self.n_agents,
                dtype=torch.float32,
                device=self.world.device,
            ) / scale
            if env_index is None:
                return fixed.unsqueeze(0).expand(self.world.batch_dim, -1).clone()
            return fixed.unsqueeze(-1)

        if env_index is None:
            batch_size = self.world.batch_dim
            random_order = torch.argsort(
                torch.rand(batch_size, self.n_agents, device=self.world.device),
                dim=1,
            )
            priority_values = torch.empty(
                (batch_size, self.n_agents),
                dtype=torch.float32,
                device=self.world.device,
            )
            ranks = torch.arange(self.n_agents, dtype=torch.float32, device=self.world.device)
            priority_values.scatter_(1, random_order, ranks.unsqueeze(0).expand(batch_size, -1))
            return priority_values / scale

        random_order = torch.argsort(torch.rand(self.n_agents, device=self.world.device))
        priority_values = torch.empty(
            self.n_agents,
            dtype=torch.float32,
            device=self.world.device,
        )
        priority_values[random_order] = torch.arange(
            self.n_agents,
            dtype=torch.float32,
            device=self.world.device,
        )
        return (priority_values / scale).unsqueeze(-1)

    def _sample_start_distances(self):
        base_start_dist = self.hub_radius + self.road_length - self.agent_dist_from_wall
        min_start_dist = self.hub_radius + self.agent_radius + 0.1
        max_spread = max(0.0, min(self.start_distance_spread, base_start_dist - min_start_dist))
        if self.start_distance_mode == "uniform" or self.n_agents <= 1 or max_spread <= 1e-6:
            return [base_start_dist for _ in range(self.n_agents)]

        if self.start_distance_mode == "staggered":
            offsets = torch.linspace(
                max_spread,
                0.0,
                steps=self.n_agents,
                dtype=torch.float32,
            )
            return [float(base_start_dist - offset.item()) for offset in offsets]

        if self.start_distance_mode == "randomized":
            offsets = torch.rand(self.n_agents) * max_spread
            return [float(base_start_dist - offset.item()) for offset in offsets]

        raise ValueError(f"Unsupported start_distance_mode: {self.start_distance_mode}")

    def info(self, agent: Agent):
        return {
            "pos_rew": self.pos_rew if self.shared_rew else agent.progress_rew,
            "final_rew": agent.arrival_rew + agent.team_rew,
            "agent_collision_rew": agent.agent_collision_rew,
            "wall_collision_rew": agent.wall_collision_rew,
            "hub_stall_rew": agent.hub_stall_rew,
            "hub_entry_rew": agent.hub_entry_rew,
            "hub_exit_rew": agent.hub_exit_rew,
            "wrong_road_rew": agent.wrong_road_rew,
            "separation_rew": agent.separation_rew,
            "stuck_conflict_rew": agent.stuck_conflict_rew,
            "step_penalty_rew": agent.step_penalty_rew,
            "goal_hold_rew": agent.goal_hold_rew,
            "goal_speed_rew": agent.goal_speed_rew,
        }

    def extra_render(self, env_index: int = 0) -> "List[Geom]":
        from vmas.simulator import rendering

        geoms: List[Geom] = []

        for i, agent1 in enumerate(self.world.agents):
            for j, agent2 in enumerate(self.world.agents):
                if j <= i:
                    continue
                agent_dist = torch.linalg.vector_norm(
                    agent1.state.pos - agent2.state.pos, dim=-1
                )
                if agent_dist[env_index] <= self.comms_range:
                    color = (0, 0, 0)
                    line = rendering.Line(
                        (agent1.state.pos[env_index]),
                        (agent2.state.pos[env_index]),
                        width=1,
                    )
                    xform = rendering.Transform()
                    line.add_attr(xform)
                    line.set_color(*color)
                    geoms.append(line)

        return geoms

    def spawn_map(self, world: World):
        self.goal_dist_from_wall = self.agent_radius + 0.05
        self.agent_dist_from_wall = 0.55

        self.road_angles = [i * 2 * math.pi / self.map_branches for i in range(self.map_branches)]
        self.active_branch_indices = self._build_active_branch_indices()

        self.side_walls = []
        self.end_walls = []
        self.hub_walls = []

        for i in range(self.map_branches):
            landmark = Landmark(
                name=f"end_wall_{i}",
                collide=True,
                shape=Line(length=self.road_width),
                color=Color.BLACK,
            )
            self.end_walls.append(landmark)
            world.add_landmark(landmark)

        for i in range(self.map_branches):
            lw1 = Landmark(
                name=f"road_{i}_left",
                collide=True,
                shape=Line(length=self.road_length),
                color=Color.BLACK,
            )
            lw2 = Landmark(
                name=f"road_{i}_right",
                collide=True,
                shape=Line(length=self.road_length),
                color=Color.BLACK,
            )
            self.side_walls.extend([lw1, lw2])
            world.add_landmark(lw1)
            world.add_landmark(lw2)

        for i in range(self.map_branches):
            theta1 = self.road_angles[i]
            theta2 = self.road_angles[(i + 1) % self.map_branches]

            cx1 = self.hub_radius * math.cos(theta1) - (self.road_width / 2) * math.sin(theta1)
            cy1 = self.hub_radius * math.sin(theta1) + (self.road_width / 2) * math.cos(theta1)

            cx2 = self.hub_radius * math.cos(theta2) + (self.road_width / 2) * math.sin(theta2)
            cy2 = self.hub_radius * math.sin(theta2) - (self.road_width / 2) * math.cos(theta2)

            length = math.hypot(cx2 - cx1, cy2 - cy1)

            hw = Landmark(
                name=f"hub_wall_{i}",
                collide=True,
                shape=Line(length=length),
                color=Color.BLACK,
            )
            self.hub_walls.append(hw)
            world.add_landmark(hw)

    def reset_map(self, env_index):
        for i in range(self.map_branches):
            theta = self.road_angles[i]

            ew = self.end_walls[i]
            ew_pos = [
                (self.hub_radius + self.road_length) * math.cos(theta),
                (self.hub_radius + self.road_length) * math.sin(theta),
            ]
            ew.set_pos(
                torch.tensor(ew_pos, dtype=torch.float32, device=self.world.device),
                batch_index=env_index,
            )
            ew.set_rot(
                torch.tensor([theta + math.pi / 2], dtype=torch.float32, device=self.world.device),
                batch_index=env_index,
            )

            d = self.hub_radius + self.road_length / 2
            sw_left = self.side_walls[2 * i]
            sw_right = self.side_walls[2 * i + 1]

            left_pos = [
                d * math.cos(theta) - (self.road_width / 2) * math.sin(theta),
                d * math.sin(theta) + (self.road_width / 2) * math.cos(theta),
            ]
            right_pos = [
                d * math.cos(theta) + (self.road_width / 2) * math.sin(theta),
                d * math.sin(theta) - (self.road_width / 2) * math.cos(theta),
            ]

            sw_left.set_pos(
                torch.tensor(left_pos, dtype=torch.float32, device=self.world.device),
                batch_index=env_index,
            )
            sw_left.set_rot(
                torch.tensor([theta], dtype=torch.float32, device=self.world.device),
                batch_index=env_index,
            )

            sw_right.set_pos(
                torch.tensor(right_pos, dtype=torch.float32, device=self.world.device),
                batch_index=env_index,
            )
            sw_right.set_rot(
                torch.tensor([theta], dtype=torch.float32, device=self.world.device),
                batch_index=env_index,
            )

            theta2 = self.road_angles[(i + 1) % self.map_branches]

            cx1 = self.hub_radius * math.cos(theta) - (self.road_width / 2) * math.sin(theta)
            cy1 = self.hub_radius * math.sin(theta) + (self.road_width / 2) * math.cos(theta)

            cx2 = self.hub_radius * math.cos(theta2) + (self.road_width / 2) * math.sin(theta2)
            cy2 = self.hub_radius * math.sin(theta2) - (self.road_width / 2) * math.cos(theta2)

            mid_x = (cx1 + cx2) / 2
            mid_y = (cy1 + cy2) / 2
            angle = math.atan2(cy2 - cy1, cx2 - cx1)

            hw = self.hub_walls[i]
            hw.set_pos(
                torch.tensor([mid_x, mid_y], dtype=torch.float32, device=self.world.device),
                batch_index=env_index,
            )
            hw.set_rot(
                torch.tensor([angle], dtype=torch.float32, device=self.world.device),
                batch_index=env_index,
            )

    def _build_active_branch_indices(self):
        if self.n_agents > self.map_branches:
            raise ValueError("n_agents cannot exceed map_branches")
        if self.n_agents == self.map_branches:
            return list(range(self.map_branches))

        # Spread active agents across the full warehouse instead of collapsing the map.
        branch_positions = torch.linspace(
            0,
            self.map_branches,
            steps=self.n_agents + 1,
            dtype=torch.float32,
        )[:-1]
        indices = torch.round(branch_positions).to(torch.long).tolist()
        indices = [idx % self.map_branches for idx in indices]

        # Resolve any duplicates by walking forward to the next free branch.
        used = set()
        resolved = []
        for idx in indices:
            while idx in used:
                idx = (idx + 1) % self.map_branches
            used.add(idx)
            resolved.append(idx)
        return resolved

    def _select_active_branch_indices(self):
        if not self.randomize_active_branches:
            return self._build_active_branch_indices()
        permutation = torch.randperm(self.map_branches).tolist()
        return permutation[: self.n_agents]

    def _default_geometry_id(self):
        return (
            f"branches{self.map_branches}_agents{self.n_agents}_"
            f"hub{self.hub_radius:.2f}_roadw{self.road_width:.2f}_roadl{self.road_length:.2f}"
        )


if __name__ == "__main__":
    scenario = Scenario()
    render_interactively(scenario, control_two_agents=True)
