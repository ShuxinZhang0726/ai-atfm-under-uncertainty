import argparse, os, yaml, pickle
from atfm_ai.sim import ATFMEnv
from atfm_ai.mpc import RobustMPC
from atfm_ai.utils import set_seed, save_artifacts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg["seed"])

    with open(cfg["env"]["state_path"], "rb") as f:
        state = pickle.load(f)
    env = ATFMEnv(state, horizon=cfg["env"]["horizon"])

    mpc = RobustMPC(lookahead=cfg["mpc"]["lookahead"],
                    chance=cfg["mpc"]["chance_constraint"],
                    risk_weight=cfg["mpc"]["risk_weight"],
                    max_gd=cfg["mpc"]["max_ground_delay_per_flight"])

    obs = env.reset()
    done = False; total_reward = 0.0
    while not done:
        action = mpc.decide(obs, env)
        obs, r, done, info = env.step(action)
        total_reward += r
    print({"total_reward": total_reward})
    os.makedirs(cfg["artifacts_dir"], exist_ok=True)
    save_artifacts(cfg, {"total_reward": float(total_reward)}, out_dir=cfg["artifacts_dir"])

if __name__ == "__main__":
    main()
