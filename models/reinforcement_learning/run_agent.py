import pandas as pd

from stable_baselines3 import PPO

from environment import MoleculeEnv

env = MoleculeEnv()

model = PPO.load(
    "ppo_molecule_agent"
)

state, _ = env.reset()

results = []

print("\nRL AGENT DECISIONS\n")

for step in range(10):

    action, _ = model.predict(
        state,
        deterministic=True
    )

    state, reward, done, trunc, info = env.step(
        action
    )

    print(
        f"Step {step+1}"
        f" | Action={action}"
        f" | Reward={reward:.2f}"
    )

    results.append({
        "step": step + 1,
        "action": int(action),
        "reward": float(reward)
    })

df = pd.DataFrame(results)

df.to_csv(
    "../../outputs/rl_decisions.csv",
    index=False
)

print("\nSaved RL Results")

