import torch
from torch import nn
from torch.distributions import Categorical
import numpy as np

class RandomPolicy:
    def __call__(self, obs):
        return np.random.randint(0, 4)

class LoadedPolicy:
    def __init__(self, path, obs_dim, act_dim):
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, act_dim)
        )
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        self.net.eval()

    def __call__(self, obs):
        with torch.no_grad():
            logits = self.net(torch.tensor(obs, dtype=torch.float32))
            return int(Categorical(logits=logits).probs.argmax().item())
