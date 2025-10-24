import argparse, os, yaml, pickle, numpy as np, torch
from torch import nn
from torch.distributions import Categorical
from atfm_ai.sim import ATFMEnv
from atfm_ai.utils import set_seed, save_artifacts

class PolicyNet(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim)
        )
    def forward(self, x):
        return self.net(x)

def ppo_like(env, cfg, out_dir):
    obs_dim = env.obs_dim
    act_dim = env.act_dim
    policy = PolicyNet(obs_dim, act_dim)
    optim = torch.optim.Adam(policy.parameters(), lr=cfg["rl"]["lr"])

    gamma = cfg["rl"]["gamma"]
    for epoch in range(cfg["rl"]["epochs"]):
        obs = torch.tensor(env.reset(), dtype=torch.float32)
        logps, rewards = [], []
        done = False
        while not done:
            logits = policy(obs)
            dist = Categorical(logits=logits)
            act = dist.sample()
            logp = dist.log_prob(act)
            nxt_obs, r, done, info = env.step(int(act))
            logps.append(logp); rewards.append(r)
            obs = torch.tensor(nxt_obs, dtype=torch.float32)

        R = 0.0; returns = []
        for r in reversed(rewards):
            R = r + gamma * R
            returns.append(R)
        returns = torch.tensor(list(reversed(returns)), dtype=torch.float32)
        logps = torch.stack(logps)
        loss = -(logps * (returns - returns.mean())/ (returns.std()+1e-6)).mean()
        optim.zero_grad(); loss.backward(); optim.step()
        print(f"epoch {epoch+1} loss={loss.item():.4f}, return={returns.mean().item():.2f}")

    os.makedirs(out_dir, exist_ok=True)
    torch.save(policy.state_dict(), os.path.join(out_dir, "policy.pt"))
    return policy

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg["seed"])

    with open(cfg["env"]["state_path"], "rb") as f:
        state = pickle.load(f)
    env = ATFMEnv(state, horizon=cfg["env"]["horizon"])

    policy = ppo_like(env, cfg, cfg["artifacts_dir"])
    save_artifacts(cfg, {"status": "trained"}, out_dir=cfg["artifacts_dir"])

if __name__ == "__main__":
    main()
