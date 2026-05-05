import math
import torch
import os
import sys
import warnings

from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.modules import ProbabilisticActor, TanhNormal, MultiAgentMLP, NormalParamExtractor
from torchrl.collectors import SyncDataCollector
from torchrl.data.replay_buffers import ReplayBuffer, LazyTensorStorage, SamplerWithoutReplacement
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from torch.optim import Adam

# Suppress TorchRL deprecation warnings for a clean terminal output
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Dynamically link the scripts folder
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from warehouse import Scenario

def main():
    print("Initializing TorchRL Multi-Agent PPO Pipeline...")
    
    device = "cpu" 
    num_envs = 32
    n_agents = 8
    max_episode_steps = 200
    frames_per_batch = num_envs * max_episode_steps
    total_iterations = 100
    algo = sys.argv[1].lower() if len(sys.argv) > 1 else "mappo"
    if algo not in {"mappo", "ippo"}:
        raise ValueError("Usage: python scripts/train_ippo.py [mappo|ippo]")
    use_centralized_critic = algo == "mappo"
    
    custom_scenario = Scenario()
    
    env = VmasEnv(
        scenario=custom_scenario,
        num_envs=num_envs,
        continuous_actions=True,
        device=device,
        n_agents=n_agents,
        max_steps=max_episode_steps,
        final_reward=1.0,
    )
    
    # ==========================================
    # 1. BUILD THE ACTOR (Decentralized Execution)
    # ==========================================
    policy_net = MultiAgentMLP(
        n_agent_inputs=env.observation_spec["agents", "observation"].shape[-1],
        n_agent_outputs=2 * env.action_spec["agents", "action"].shape[-1], 
        n_agents=n_agents,
        centralized=False, # Actor ONLY sees local LiDAR
        share_params=True,
        device=device,
        depth=2,
        num_cells=64,
    )

    policy_module = TensorDictModule(policy_net, in_keys=[("agents", "observation")], out_keys=[("agents", "param")])
    extractor = TensorDictModule(NormalParamExtractor(), in_keys=[("agents", "param")], out_keys=[("agents", "loc"), ("agents", "scale")])
    policy_seq = TensorDictSequential(policy_module, extractor)

    safe_action_limit = 0.49 * custom_scenario.u_range / math.sqrt(2.0)
    actor_action_spec = env.action_spec["agents", "action"].clone()
    actor_action_spec.space.low.fill_(-safe_action_limit)
    actor_action_spec.space.high.fill_(safe_action_limit)

    actor = ProbabilisticActor(
        module=policy_seq,
        spec=actor_action_spec,
        in_keys=[("agents", "loc"), ("agents", "scale")],
        out_keys=[("agents", "action")],
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low": -safe_action_limit,
            "high": safe_action_limit,
        },
        return_log_prob=True,
    )

    # ==========================================
    # 2. BUILD THE CRITIC (Centralized Training / MAPPO)
    # ==========================================
    critic_net = MultiAgentMLP(
        n_agent_inputs=env.observation_spec["agents", "observation"].shape[-1],
        n_agent_outputs=1, 
        n_agents=n_agents,
        centralized=use_centralized_critic,
        share_params=True,
        device=device,
        depth=2,
        num_cells=64,
    )

    critic = TensorDictModule(
        critic_net,
        in_keys=[("agents", "observation")],
        out_keys=[("agents", "state_value")] 
    )

    # ==========================================
    # 3. SETUP PPO LOSS & MEMORY BUFFER
    # ==========================================
    advantage_module = GAE(
        gamma=0.99, 
        lmbda=0.90, 
        value_network=critic, 
        average_gae=True,
    )

    # FIX: We now explicitly tell GAE where to write the 'advantage' and 'value_target'
    advantage_module.set_keys(
        value=("agents", "state_value"),
        reward=("agents", "reward"),
        done=("agents", "done"),
        terminated=("agents", "terminated"),
        advantage=("agents", "advantage"),         # <--- Added
        value_target=("agents", "value_target")    # <--- Added
    )

    loss_module = ClipPPOLoss(
        actor_network=actor,
        critic_network=critic,
        clip_epsilon=0.2,
        entropy_bonus=True,
        entropy_coeff=0.01, 
    )
    
    loss_module.set_keys(
        action=("agents", "action"),
        sample_log_prob=("agents", "action_log_prob"),
        value=("agents", "state_value"),
        advantage=("agents", "advantage"),
        value_target=("agents", "value_target")
    )

    optimizer = Adam(loss_module.parameters(), lr=3e-4)

    collector = SyncDataCollector(
        env,
        actor,
        frames_per_batch=frames_per_batch,
        total_frames=frames_per_batch * total_iterations,
        device=device,
    )

    # ==========================================
    # 4. THE TRAINING LOOP
    # ==========================================
    algo_name = "MAPPO" if use_centralized_critic else "IPPO"
    print(f"\nStarting {algo_name} training...\n")
    
    for i, data in enumerate(collector):
        
        with torch.no_grad():
            # --- TENSOR SHAPE BROADCASTING ---
            done = data.get("done")
            terminated = data.get("terminated", done) 
            next_done = data.get(("next", "done"))
            next_terminated = data.get(("next", "terminated"), next_done)

            data["agents", "done"] = done.unsqueeze(-2).expand(*done.shape[:-1], n_agents, 1).clone()
            data["agents", "terminated"] = terminated.unsqueeze(-2).expand(*terminated.shape[:-1], n_agents, 1).clone()
            data["next", "agents", "done"] = next_done.unsqueeze(-2).expand(*next_done.shape[:-1], n_agents, 1).clone()
            data["next", "agents", "terminated"] = next_terminated.unsqueeze(-2).expand(*next_terminated.shape[:-1], n_agents, 1).clone()
            
            # --- 1. CALCULATE VALUES AND ADVANTAGES FIRST ---
            # This calls the Centralized Critic and populates "state_value" and "advantage"
            data = advantage_module(data)

            # --- 2. HARDCODED DEBUG PRINTS ---
            if i == 0:
                print("--- DEBUG: TENSOR SHAPES AFTER GAE ---")
                print(f"Value shape:     {data['agents', 'state_value'].shape}")
                print(f"Advantage shape: {data['agents', 'advantage'].shape}")
                print(f"Reward shape:    {data['next', 'agents', 'reward'].shape}")
                print(f"Done shape:      {data['agents', 'done'].shape}")
                print("--------------------------------------")

        replay_buffer = ReplayBuffer(
            storage=LazyTensorStorage(max_size=data.numel()),
            sampler=SamplerWithoutReplacement(),
        )
        data_reshape = data.reshape(-1)
        replay_buffer.extend(data_reshape)
        
        for _ in range(10):
            for _ in range(frames_per_batch // 400): 
                subdata = replay_buffer.sample(400)
                
                loss_vals = loss_module(subdata)
                loss_value = loss_vals["loss_objective"] + loss_vals["loss_critic"] + loss_vals["loss_entropy"]
                
                loss_value.backward()
                torch.nn.utils.clip_grad_norm_(loss_module.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                
        # Calculate the average reward safely
        avg_reward = data["next", "agents", "reward"].mean().item()
        done_rate = data["next", "done"].float().mean().item()
        print(
            f"Iteration {i+1}/{total_iterations} | "
            f"Mean reward: {avg_reward:.4f} | Done rate: {done_rate:.3f}"
        )

    print(f"\nTraining complete for {algo_name}.")

if __name__ == "__main__":
    main()
