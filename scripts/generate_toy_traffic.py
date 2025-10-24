import argparse, os, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_airports", type=int, default=6)
    ap.add_argument("--n_sectors", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    airports = pd.DataFrame({
        "airport_id": np.arange(args.n_airports),
        "base_demand": rng.integers(10, 30, size=args.n_airports)
    })

    demand_mat = []
    for t in range(args.horizon):
        factor = 1.0 + 0.4*np.sin(2*np.pi*t/24)
        demand_mat.append((airports["base_demand"]*factor + rng.normal(0,1,args.n_airports)).clip(0))
    demand = pd.DataFrame(demand_mat, columns=[f"a{i}" for i in airports.airport_id])

    airports.to_csv(os.path.join(args.out, "airports.csv"), index=False)
    demand.to_csv(os.path.join(args.out, "demand.csv"), index=False)

    sectors = pd.DataFrame({
        "sector_id": np.arange(args.n_sectors),
        "base_capacity": rng.integers(15, 30, size=args.n_sectors)
    })
    sectors.to_csv(os.path.join(args.out, "sectors.csv"), index=False)

    routes = []
    for rid in range(args.n_airports * 8):
        o, d = rng.integers(0, args.n_airports, size=2)
        path_len = rng.integers(2, 5)
        path = ",".join(map(str, rng.choice(args.n_sectors, size=path_len, replace=False)))
        routes.append([rid, o, d, path])
    routes = pd.DataFrame(routes, columns=["route_id","origin","destination","path"])
    routes.to_csv(os.path.join(args.out,"routes.csv"), index=False)

    rows = []
    for t in range(args.horizon):
        for s in range(args.n_sectors):
            base = rng.uniform(0.7, 1.0)
            if rng.random() < 0.15:
                base = rng.uniform(0.4, 0.7)
            rows.append([t, s, base])
    weather = pd.DataFrame(rows, columns=["t","sector_id","capacity_factor"])
    pq.write_table(pa.Table.from_pandas(weather), os.path.join(args.out,"weather.parquet"))
    print(f"Wrote toy traffic to {args.out}")

if __name__ == "__main__":
    main()
