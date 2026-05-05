import os
import heapq
import math
import random
import sys
import time

# Dynamically link the scripts folder so we can import the engine and scenario
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from continuous_engine import ContinuousCollisionEngine

class Node:
    def __init__(self, x, y, t, g, h, parent=None):
        self.x = x
        self.y = y
        self.t = t
        self.g = g
        self.h = h
        self.f = g + h
        self.parent = parent

    def __lt__(self, other):
        if self.f == other.f:
            return self.h < other.h
        return self.f < other.f

class PriorityAStar:
    def __init__(self, n_agents=8, scenario_overrides=None, step_size=0.1, verbose=False, seed=None):
        self.engine = ContinuousCollisionEngine(
            n_agents=n_agents,
            scenario_overrides=scenario_overrides,
            verbose=verbose,
            seed=seed,
        )
        self.step_size = step_size
        self.angles = [i * (math.pi / 4) for i in range(8)]
        self.verbose = verbose
        
    def heuristic(self, x1, y1, x2, y2):
        return math.hypot(x2 - x1, y2 - y1)

    def get_neighbors(self, node):
        neighbors = []
        next_t = node.t + 1
        
        # Action 1: Wait in place
        neighbors.append((node.x, node.y, next_t))
        
        # Action 2-9: Move in 8 different directions
        for angle in self.angles:
            new_x = node.x + self.step_size * math.cos(angle)
            new_y = node.y + self.step_size * math.sin(angle)
            neighbors.append((new_x, new_y, next_t))
            
        return neighbors

    def plan_single_agent(self, start_x, start_y, goal_x, goal_y, prior_paths, agent_name, max_steps=300):
        if self.verbose:
            print(f"  Planning for {agent_name}...")
        
        open_set = []
        closed_set = set()
        
        start_h = self.heuristic(start_x, start_y, goal_x, goal_y)
        start_node = Node(start_x, start_y, 0, 0, start_h)
        heapq.heappush(open_set, start_node)
        
        nodes_expanded = 0

        while open_set:
            current = heapq.heappop(open_set)
            nodes_expanded += 1
            
            state_key = (round(current.x, 1), round(current.y, 1), current.t)
            
            if state_key in closed_set:
                continue
            closed_set.add(state_key)

            if self.heuristic(current.x, current.y, goal_x, goal_y) < (self.engine.agent_radius / 2):
                if self.verbose:
                    print(
                        f"    -> Success! {agent_name} found path in {current.t} steps "
                        f"(Expanded {nodes_expanded} nodes)."
                    )
                return self.reconstruct_path(current)
            
            if current.t >= max_steps:
                continue

            for (nx, ny, nt) in self.get_neighbors(current):
                if self.engine.is_static_collision(nx, ny):
                    continue
                    
                if self.engine.is_dynamic_collision(nx, ny, nt, prior_paths):
                    continue
                
                move_cost = 1.0 if (nx != current.x or ny != current.y) else 1.5
                g_cost = current.g + move_cost
                h_cost = self.heuristic(nx, ny, goal_x, goal_y)
                
                neighbor_node = Node(nx, ny, nt, g_cost, h_cost, parent=current)
                heapq.heappush(open_set, neighbor_node)
                
        if self.verbose:
            print(f"    -> FAILED! {agent_name} blocked completely.")
        return None

    def reconstruct_path(self, node):
        path = {}
        current = node
        while current is not None:
            path[current.t] = (current.x, current.y)
            current = current.parent
        return path

def visualize_paths(engine, prior_paths, agent_order):
    import matplotlib.pyplot as plt

    print("\nVisualizing successful paths...")
    plt.figure(figsize=(8, 8))
    
    circle = plt.Circle((0, 0), engine.scenario.hub_radius, color='lightgray', fill=True, label="Hub")
    plt.gca().add_patch(circle)
    
    colors = ['red', 'green', 'blue', 'gray', 'yellow', 'purple', 'cyan', 'orange']
    for i, path in enumerate(prior_paths):
        original_agent_index = int(agent_order[i].split('_')[1])
        
        sorted_times = sorted(path.keys())
        xs = [path[t][0] for t in sorted_times]
        ys = [path[t][1] for t in sorted_times]
        
        plt.plot(xs, ys, marker='.', markersize=4, color=colors[original_agent_index], label=f"{agent_order[i]}")
        plt.plot(xs[0], ys[0], marker='o', markersize=8, color=colors[original_agent_index])
        plt.plot(xs[-1], ys[-1], marker='x', markersize=10, color=colors[original_agent_index])

    plt.title("Priority A* Continuous Spatiotemporal Paths")
    plt.xlabel("X (meters)")
    plt.ylabel("Y (meters)")
    plt.xlim(-3, 3)
    plt.ylim(-3, 3)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    start_time = time.time()
    planner = PriorityAStar(verbose=True, seed=0)
    agents = planner.engine.env.scenario.world.agents
    
    max_retries = 20
    success = False
    
    for attempt in range(max_retries):
        print(f"\n--- Attempt {attempt + 1}/{max_retries} with randomized priorities ---")
        prior_paths = []
        
        # Shuffle the planning order!
        agent_indices = list(range(len(agents)))
        random.shuffle(agent_indices)
        agent_order_names = []
        
        attempt_failed = False
        
        for idx in agent_indices:
            agent = agents[idx]
            agent_order_names.append(agent.name)
            
            start_x = agent.state.pos[0, 0].item()
            start_y = agent.state.pos[0, 1].item()
            goal_x = agent.goal.state.pos[0, 0].item()
            goal_y = agent.goal.state.pos[0, 1].item()
            
            path = planner.plan_single_agent(start_x, start_y, goal_x, goal_y, prior_paths, agent.name)
            
            if path is not None:
                prior_paths.append(path)
            else:
                attempt_failed = True
                break
                
        if not attempt_failed:
            print(f"\nSUCCESS! Found a valid priority sequence on attempt {attempt + 1}")
            print(f"Total Search Time: {time.time() - start_time:.2f} seconds")
            visualize_paths(planner.engine, prior_paths, agent_order_names)
            success = True
            break
            
    if not success:
        print("\nFATAL: Could not find a collision-free path after maximum retries. The scenario may be too congested.")
