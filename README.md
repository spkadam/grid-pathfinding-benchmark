## Dijkstra v/s A* Grid Search Benchmark

This folder contains a self-contained benchmark for comparing **Dijkstra** and **A\*** pathfinding on 2-D occupancy grids.

| Dijkstra | A* |
|:---:|:---:|
| <img src="dijkstra.png" width="400"> | <img src="a*.png" width="400"> |

## Files

| File | Description |
|---|---|
| `grid_search_benchmark.cpp` | Benchmark source. Implements Dijkstra and A\* on a grid, measures five metrics (computation time, memory usage, path optimality, CPU utilisation, and cache performance), and optionally visualises results with OpenCV. |
| `warehouse_map_real.pgm` | A 125 × 126 PGM occupancy grid representing a real warehouse floor plan, used as the default test map. Sourced from [AlexanderRex/warehouse_project](https://github.com/AlexanderRex/warehouse_project/blob/master/map_server/config/warehouse_map_real.pgm). |

## Building

```bash
g++ -std=c++17 -O2 -o grid_bench grid_search_benchmark.cpp \
    $(pkg-config --cflags --libs opencv4)
```

## Usage

### Warehouse map (recommended starting point)

```bash
# 5 runs, text-only output
./grid_bench map warehouse_map_real.pgm

# 5 runs with OpenCV visualisation
./grid_bench map warehouse_map_real.pgm 5 vis
```

### Synthetic grid

```bash
./grid_bench                          # 30×30, 0% obstacles, 5 runs
./grid_bench 100                      # 100×100
./grid_bench 100 1.0 1.0 5 20        # 100×100, 20% obstacle density
```

### Sweep mode (multiple sizes & densities)

```bash
./grid_bench sweep                    # full sweep, 5 runs each
./grid_bench sweep 10                 # full sweep, 10 runs each
```

### CSV output

Set `BENCH_CSV=1` to emit machine-readable CSV rows:

```bash
BENCH_CSV=1 ./grid_bench map warehouse_map_real.pgm
```

## Metrics reported

1. **Path computation time** — wall-clock and CPU time (µs)
2. **Memory usage** — peak RSS delta and data-structure sizes
3. **Path optimality** — path length and total g-cost
4. **CPU utilisation** — user + system time, CPU %
5. **Cache performance** — L1d misses, LLC misses via `perf_event_open`

> For hardware cache counters, run as root or set
> `echo 1 > /proc/sys/kernel/perf_event_paranoid`.
