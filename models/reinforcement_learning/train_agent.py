from stable_baselines3 import PPO
from environment import MoleculeEnv

env = MoleculeEnv()

model = PPO(
    "MlpPolicy",
    env,
    verbose=1
)

print("\nTraining RL Agent...\n")

model.learn(
    total_timesteps=10000
)

model.save(
    "ppo_molecule_agent"
)

print("\nTraining Complete!")
print("Model Saved: ppo_molecule_agent")

