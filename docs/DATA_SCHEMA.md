# Data Schema

## Raw
- airports.csv: airport_id, base_demand
- demand.csv: per-time demand rates
- sectors.csv: sector_id, base_capacity
- routes.csv: route_id, origin, destination, path (comma-separated sector ids)
- weather.parquet: t, sector_id, capacity_factor (0..1)

## Processed
- state.pkl: serialized object with network graph, demand scenarios, capacity scenarios, mappings.
