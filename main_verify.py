import sys
import torch
from benchmarl.algorithms import IppoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

def run_day_1_check():
    print("--- 🏁 Day 1 Verification ---")
    
    # 1. Version Check
    print(f"🐍 Python: {sys.version.split()[0]}")
    
    # 2. Device Check
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"🍏 Device: {device.upper()}")

    # 3. Dummy BenchMARL Run
    print("🚀 Initializing VMAS Multi-Give-Way...")

    
    # The "BenchMARL Way" is to get defaults from YAML and then override
    experiment_config = ExperimentConfig.get_from_yaml()

    experiment_config.loggers = []
    batch_size = 500
    # Override with your specific settings
    experiment_config.sampling_device = device
    experiment_config.train_device = device
    experiment_config.max_n_iters = 5
    experiment_config.on_policy_n_minibatch_iters = 1  
    experiment_config.on_policy_collected_frames_per_batch = batch_size  
    experiment_config.evaluation_interval = batch_size 
    experiment_config.checkpoint_interval = batch_size
    experiment_config.render = False

    experiment = Experiment(
        task=VmasTask.MULTI_GIVE_WAY.get_from_yaml(),
        algorithm_config=IppoConfig.get_from_yaml(),
        model_config=MlpConfig.get_from_yaml(),
        seed=0,
        config=experiment_config,
    )
    
    try:
        experiment.run()
        print("\n✅ PIPELINE VERIFIED: Code, Simulator, and GPU are working.")
    except Exception as e:
        print(f"\n❌ PIPELINE FAILED: {e}")

if __name__ == "__main__":
    run_day_1_check()