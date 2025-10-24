import argparse, os, pickle, json, torch
from atfm_ai.sim import ATFMEnv
from atfm_ai.policies import RandomPolicy, LoadedPolicy
from atfm_ai.metrics import evaluate_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--policies", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    args = ap.parse_args()

    with open(args.state, "rb") as f:
        state = pickle.load(f)

    results = {}
    cand = {"random": RandomPolicy()}
    ppo_path = os.path.join(args.policies, "ppo_toy", "policy.pt")
    if os.path.exists(ppo_path):
        cand["ppo_toy"] = LoadedPolicy(ppo_path, obs_dim=64, act_dim=4)

    for name, pol in cand.items():
        metrics = evaluate_metrics(state, pol, episodes=args.episodes)
        results[name] = metrics
        print(name, metrics)

    with open(os.path.join(args.policies, "eval_results.json"), "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
