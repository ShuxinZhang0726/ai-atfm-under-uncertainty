# System Architecture

**Loop:** scenario generation → state estimation → decision (MPC/RL) → apply initiatives → simulate → metrics

- **Network**: airports, sectors, routes (graph).
- **Uncertainty**: weather-driven capacity reductions; demand forecast noise; partial observability (POMDP).
- **Decision Layer**:
  - Robust MPC: receding horizon with worst-case or chance constraints on capacity.
  - Stochastic Programming: scenario tree mini-batch with expected-cost objective.
  - RL: PPO-like policy with observations (queues, capacities, sector loads, weather features).
- **Initiatives**: GDP/AFP/CTOP slot allocation, MIT restrictions, rerouting, ground holds.
- **Simulator**: advances time, updates queues/flows, applies capacity constraints & delays.
