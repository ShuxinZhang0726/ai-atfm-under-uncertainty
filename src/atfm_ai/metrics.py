import numpy as np
from .sim import ATFMEnv

def rollout_once(state, policy, horizon=24):
    env = ATFMEnv(state, horizon=horizon)
    obs = env.reset()
    done = False
    total_reward = 0.0
    overloads = []
    while not done:
        action = policy(obs)
        obs, r, done, info = env.step(action)
        total_reward += r
        overloads.append(info.get("overload", 0.0))
    return {"return": float(total_reward), "overload_sum": float(np.sum(overloads))}

def evaluate_metrics(state, policy, episodes=50):
    rets, ovs = [], []
    for _ in range(episodes):
        out = rollout_once(state, policy, horizon=state["horizon"])
        rets.append(out["return"]); ovs.append(out["overload_sum"])
    return {"avg_return": float(np.mean(rets)), "avg_overload": float(np.mean(ovs))}
