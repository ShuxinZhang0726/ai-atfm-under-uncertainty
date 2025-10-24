# ai-atfm-under-uncertainty

**AI for Air Traffic Flow Management Under Uncertainty**

A research-grade, production-friendly repository for modeling and solving **Air Traffic Flow Management (ATFM)** under **weather, demand, and capacity uncertainty**. Includes simulation environment, stochastic/robust optimizers, RL baselines, experiment configs, docs, tests, CI, and reproducibility tooling.

> TL;DR: Generate probabilistic weather/capacity scenarios → simulate sector/network state → optimize initiatives (GDP/AFP/CTOP, Miles-in-Trail, reroutes) via **robust MPC** or **RL (PPO-style)** → evaluate delay, throughput, equity, and safety proxies across Monte Carlo scenarios.

## Key Features
- **ATFM simulator** with sectors, airports, routes, capacities, demand, and stochastic weather fields
- **Uncertainty modeling**: scenario trees, probabilistic capacity forecasts, partial observability
- **Solvers**: Robust/Chance-Constrained MPC, Stochastic Programming baseline, RL (policy gradient)
- **Initiatives**: GDP/AFP/CTOP-style slot controls, Ground Delay Programs, rerouting
- **Metrics**: total delay, airborne delay proxy, cancellations proxy, sector overload violations, fairness (Gini), robustness
- **Reproducibility**: seeds, pinned deps, configs, artifact manifests, tests, CI

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pre-commit install
make test
```

## Minimal demo
```bash
# 1) Generate a toy network and stochastic scenarios
python scripts/generate_toy_traffic.py --out data/raw/toy --n_airports 6 --n_sectors 12 --horizon 24

# 2) Build state space (observations & transitions)
python scripts/build_state_space.py --in data/raw/toy --out data/processed/toy_state.pkl

# 3) Train an RL baseline (simple PPO-like policy)
python scripts/train_rl.py configs/rl_ppo_toy.yaml

# 4) Simulate with Robust MPC baseline
python scripts/simulate_atfm.py configs/robust_mpc_toy.yaml

# 5) Evaluate policies across Monte Carlo weather scenarios
python scripts/evaluate_policies.py --state data/processed/toy_state.pkl --policies runs/policies --episodes 50
```

## Project Layout
```
.
├── src/atfm_ai/...
├── scripts/
├── configs/
├── docs/
├── tests/
└── .github/workflows/
```

## Citation
If you use this repository, please cite using `CITATION.cff` or `docs/references.bib`.
