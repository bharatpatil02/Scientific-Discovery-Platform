from environment import MoleculeEnv

env = MoleculeEnv()

state, _ = env.reset()

print("Initial State:", state)

for i in range(5):

    action = env.action_space.sample()

    state, reward, done, trunc, info = env.step(action)

    print(
        f"Action={action} "
        f"State={state} "
        f"Reward={reward:.2f}"
    )

    