# Summary: TUM Parallel Online Reservoir Sampling (2019-2023)

- **Main takeaway:** Piggybacking Vitter Algorithm L onto normal scans inside thread-local `DriverScratch` reservoirs, followed by weighted/hypergeometric chunk merge on completion, maintains exact uniform random samples (`k/N` inclusion probability even across skewed chunk sizes) at `< 0.01%` hot-path overhead and zero lock contention.
- **Fit to SAGAX:** Maps 1-to-1 to SAGAX's per-core `Workspace` / `DriverScratch` + `RunMemory` model; requires zero new dependencies and eliminates stale static statistics.
- **Cross-node fit:** Combined with Rendezvous (HRW) hashing over PINC / `PlanArtifact` v2, collections exchange compact merged reservoirs across nodes with zero central catalog bottleneck.
