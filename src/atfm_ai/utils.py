import os, json, random, numpy as np

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)

def save_artifacts(cfg, metrics, out_dir):
    with open(os.path.join(out_dir, "config_used.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
