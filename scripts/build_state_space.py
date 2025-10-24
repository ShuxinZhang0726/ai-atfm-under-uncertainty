import argparse, os, pickle, pandas as pd, pyarrow.parquet as pq

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    airports = pd.read_csv(os.path.join(args.inp,"airports.csv"))
    demand = pd.read_csv(os.path.join(args.inp,"demand.csv"))
    sectors = pd.read_csv(os.path.join(args.inp,"sectors.csv"))
    routes = pd.read_csv(os.path.join(args.inp,"routes.csv"))
    weather = pq.read_table(os.path.join(args.inp,"weather.parquet")).to_pandas()

    state = {
        "airports": airports,
        "demand": demand,
        "sectors": sectors,
        "routes": routes,
        "weather": weather,
        "horizon": weather["t"].max()+1
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(state, f)
    print(f"Built state space at {args.out}")

if __name__ == "__main__":
    main()
