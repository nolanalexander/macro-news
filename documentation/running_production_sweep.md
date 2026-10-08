# Running the Production Model Sweep (UVA Rivanna / Afton)

The sweep is organized as a fine-grained SLURM array: ~2,970 single-core
tasks, each running one terminal leaf of the grid. Hyperparameter inner-CV
is preserved — only the outer sweep is parallelized.

## One-time setup

```bash
# 1. Build the dispatch grid (writes data/processed/grid.csv)
uv run python pysrc/build_grid.py

# 2. Precompute 60 aggregated panels as parquet
#    (2 asset_class x 3 feature_type x 5 signal_combo x 2 horizon)
uv run python pysrc/preprocess_panels.py
```

## Launch the main array

```bash
# Chain the aggregator after the array using SLURM job-dependency.
JOBID=$(sbatch --parsable macro_news_slurm.sh)
sbatch --dependency=afterok:$JOBID macro_news_aggregate_slurm.sh
```

`macro_news_slurm.sh` configuration (edit the header to tune):

| Directive | Value | Why |
|---|---|---|
| `--cpus-per-task` | 1 | 1-core jobs schedule fastest on standard partition |
| `--mem` | 4G | Panel + GDELT fit easily in 4 GB per task |
| `-t` | 2:00:00 | Worst-case leaf is pooled × RF × 1 config: ~45 min |
| `--array=0-2969%500` | 2,970 tasks, 500 concurrent | %500 stays under the standard QoS array cap; raise if your account allows |

## Launch locally (one leaf at a time)

```bash
bash macro_news_slurm.sh -i 0       # first leaf
bash macro_news_slurm.sh -i 180     # first individual leaf (Australia)
bash macro_news_slurm.sh -i 2969    # last leaf
```

The grid row for any index is at `data/processed/grid.csv` line
`$INDEX + 2` (header + 1-indexed).

## After the sweep: paper tables

```bash
uv run python pysrc/generate_latex_snippets.py
cd latex/macro_news && bash build.sh
```

## Expected wall clock

- Longest single leaf: ~45 min (pooled × RF × 1 config, inner CV preserved).
- Fast leaves: pooled × penalized ~1 min; individual × penalized ~10 s;
  individual × GBT ~1 min; individual × RF ~5 min.
- With 500 concurrent array tasks: full sweep drains in ~1–2 hours wall clock.
- Aggregator takes ~5 min per asset class.

## Resume semantics

- `build_grid.py` is deterministic — re-running produces the same grid.csv.
- Each leaf writes a per-leaf metrics CSV, so there is no shared-file write
  contention and no checkpoint race.
- Re-launching the array over an existing output directory: individual-mode
  leaves skip any `(reg_method, portfolio_method, region)` tuple already in
  the leaf's metrics file. Pooled-mode leaves do the same. Delete the leaf
  file to force a re-run.
- The aggregator is idempotent: re-running simply overwrites the aggregated
  metrics with the latest set of per-country forecast shards it finds.
