class RobustMPC:
    def __init__(self, lookahead=6, chance=0.1, risk_weight=10.0, max_gd=120):
        self.L = lookahead
        self.chance = chance
        self.risk_weight = risk_weight
        self.max_gd = max_gd

    def decide(self, obs, env):
        # Heuristic placeholder: if capacity proxy low, increase GDP severity.
        cap_proxy = obs[0]
        if cap_proxy < 0.6:
            return 3
        elif cap_proxy < 0.75:
            return 2
        elif cap_proxy < 0.9:
            return 1
        return 0
