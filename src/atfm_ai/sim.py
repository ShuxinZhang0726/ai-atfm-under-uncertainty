import numpy as np

class ATFMEnv:
    """
    Minimal ATFM toy environment.
    Observation: fixed-size vector (queues, capacities proxy, weather proxy).
    Actions: 0..3 GDP severity levels.
    Reward: negative weighted sum of total delay + overload penalties.
    """
    def __init__(self, state, horizon=24):
        self.state = state
        self.t = 0
        self.horizon = horizon
        self.act_dim = 4
        self.obs_dim = 64
        self._rng = np.random.default_rng(123)
        self.queues = np.zeros(len(state["airports"]), dtype=float)

    def reset(self):
        self.t = 0
        self.queues[:] = 0.0
        return self._observe()

    def _observe(self):
        h = self.state["horizon"]
        feat = np.zeros(self.obs_dim, dtype=float)
        w = self.state["weather"]
        cap = w[w["t"]==self.t]["capacity_factor"].mean() if (self.t < h) else 1.0
        feat[:3] = [cap, self.queues.mean(), self._rng.normal(0, 0.1)]
        return feat

    def step(self, action:int):
        demand_now = self.state["demand"].iloc[self.t].sum()
        cap_factor = self.state["weather"][self.state["weather"]["t"]==self.t]["capacity_factor"].mean()
        base_capacity = self.state["sectors"]["base_capacity"].sum()
        capacity = base_capacity * cap_factor

        gd_multiplier = [0.0, 0.2, 0.4, 0.6][action]
        ground_delay_added = gd_multiplier * demand_now * 0.5
        effective_demand = demand_now * (1.0 - gd_multiplier)

        total_in = effective_demand + self.queues.sum()*0.1
        overload = max(0.0, total_in - capacity)
        self.queues += overload * 0.1

        reward = - (ground_delay_added + overload*2.0 + self.queues.sum()*0.1)

        self.t += 1
        done = self.t >= self.horizon
        return self._observe(), float(reward), done, {"overload": float(overload)}
