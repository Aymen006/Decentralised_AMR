import sys
import os
import math

import torch

# Dynamically link the scripts folder so we can import the scenario
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from warehouse import Scenario
from vmas import make_env


class ContinuousCollisionEngine:
    def __init__(
        self,
        n_agents=8,
        scenario_overrides=None,
        safety_margin=0.01,
        verbose=False,
        seed=None,
    ):
        self.verbose = verbose
        if self.verbose:
            print("Initializing Continuous Collision Engine...")
        self.scenario = Scenario()
        scenario_kwargs = scenario_overrides.copy() if scenario_overrides else {}
        self.env = make_env(
            scenario=self.scenario,
            num_envs=1,
            device="cpu",
            continuous_actions=True,
            seed=seed,
            n_agents=n_agents,
            **scenario_kwargs,
        )
        self.env.reset()
        
        self.agent_radius = self.scenario.agent_radius
        self.safe_wall_dist = self.agent_radius + safety_margin
        self.safe_agent_dist = (self.agent_radius * 2) + safety_margin
        
        self.walls = self._extract_walls()
        if self.verbose:
            print(f"Extracted {len(self.walls)} continuous wall segments.")

    def get_state_snapshot(self):
        agents = self.env.scenario.world.agents
        positions = [[float(agent.state.pos[0, 0].item()), float(agent.state.pos[0, 1].item())] for agent in agents]
        goals = [[float(agent.goal.state.pos[0, 0].item()), float(agent.goal.state.pos[0, 1].item())] for agent in agents]
        velocities = [[float(agent.state.vel[0, 0].item()), float(agent.state.vel[0, 1].item())] for agent in agents]
        return {
            "positions": positions,
            "goals": goals,
            "velocities": velocities,
            "scenario_metadata": getattr(self.env.scenario, "current_episode_metadata", None),
        }

    def set_state_snapshot(self, snapshot):
        agents = self.env.scenario.world.agents
        device = self.env.scenario.world.device
        for agent, position, goal, velocity in zip(
            agents,
            snapshot["positions"],
            snapshot["goals"],
            snapshot.get("velocities", [[0.0, 0.0]] * len(agents)),
        ):
            agent.set_pos(torch.tensor(position, dtype=torch.float32, device=device), batch_index=0)
            agent.goal.set_pos(torch.tensor(goal, dtype=torch.float32, device=device), batch_index=0)
            agent.state.vel[0] = torch.tensor(velocity, dtype=torch.float32, device=device)
            if hasattr(agent, "priority_scalar"):
                agent.priority_scalar[0] = agent.priority_scalar[0]
        scenario_metadata = snapshot.get("scenario_metadata")
        if scenario_metadata is not None:
            self.env.scenario.current_episode_metadata = scenario_metadata

    def _extract_walls(self):
        walls = []
        for landmark in self.env.scenario.world.landmarks:
            if landmark.collide:
                pos_x = landmark.state.pos[0, 0].item()
                pos_y = landmark.state.pos[0, 1].item()
                rot = landmark.state.rot[0, 0].item()
                length = landmark.shape.length
                
                dx = (length / 2) * math.cos(rot)
                dy = (length / 2) * math.sin(rot)
                p1 = (pos_x - dx, pos_y - dy)
                p2 = (pos_x + dx, pos_y + dy)
                
                walls.append((p1, p2))
        return walls

    def point_to_segment_distance(self, px, py, ax, ay, bx, by):
        ab2 = (bx - ax)**2 + (by - ay)**2
        if ab2 == 0:
            return math.hypot(px - ax, py - ay)
        
        t = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / ab2
        t = max(0.0, min(1.0, t))
        
        proj_x = ax + t * (bx - ax)
        proj_y = ay + t * (by - ay)
        
        return math.hypot(px - proj_x, py - proj_y)

    def is_in_free_space(self, x, y):
        """Strict bounds check: Returns True only if (x, y) is inside the playable map area."""
        # 1. Check if inside the central hub area
        if math.hypot(x, y) <= self.scenario.hub_radius:
            return True
            
        # 2. Check if inside any of the 8 road bounds
        for i in range(self.scenario.map_branches):
            theta = self.scenario.road_angles[i]
            
            # Rotate point to align with the road's local axis
            cos_t = math.cos(-theta)
            sin_t = math.sin(-theta)
            local_x = x * cos_t - y * sin_t
            local_y = x * sin_t + y * cos_t
            
            # Check if within the road's bounding box
            # X must be positive (outwards from center) and within road length
            # Y must be within half the road width
            if (0 <= local_x <= self.scenario.hub_radius + self.scenario.road_length and
                abs(local_y) <= self.scenario.road_width / 2.0):
                return True
                
        return False

    def is_static_collision(self, x, y):
        """Checks if a coordinate hits a wall OR is outside the playable map."""
        # NEW: Defense in depth! If it's outside the map, it's an automatic collision.
        if not self.is_in_free_space(x, y):
            return True

        # Existing: Check distance to all fences
        for (p1, p2) in self.walls:
            dist = self.point_to_segment_distance(x, y, p1[0], p1[1], p2[0], p2[1])
            if dist < self.safe_wall_dist:
                return True
        return False

    def is_dynamic_collision(self, x, y, t, prior_paths):
        for path in prior_paths:
            max_t = max(path.keys()) if path else -1
            check_t = t if t in path else max_t
            
            if check_t != -1:
                other_x, other_y = path[check_t]
                dist = math.hypot(x - other_x, y - other_y)
                if dist < self.safe_agent_dist:
                    return True
        return False

if __name__ == "__main__":
    engine = ContinuousCollisionEngine(verbose=True)
    
    print(f"Is (0, 0) a collision? {engine.is_static_collision(0, 0)} (Should be False, center of hub)")
    print(f"Is (0.5, 0.6) a collision? {engine.is_static_collision(0.5, 0.6)} (Should be True, touching a wall)")
    print(f"Is (1.5, 0.6) a collision? {engine.is_static_collision(1.5, 0.6)} (Should be True, outside in the void)")
