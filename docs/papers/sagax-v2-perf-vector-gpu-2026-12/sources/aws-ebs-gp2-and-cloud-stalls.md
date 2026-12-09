https://docs.aws.amazon.com/ebs/latest/userguide/general-purpose.html
https://docs.aws.amazon.com/ebs/latest/userguide/ebs-io-characteristics.html

AWS EBS `gp2` volume specifications, burst-balance stalls, and Linux cloud VM I/O & memory behavior.

Load-bearing facts:
- `gp2` baseline IOPS: 3 IOPS per GiB (minimum 100 IOPS below 33.33 GiB; e.g., 100 GiB = 300 IOPS).
- `gp2` burst ceiling: up to 3,000 IOPS for volumes < 1 TiB using an initial 5.4M I/O credit bucket (~30 minutes at 3,000 IOPS). Once `BurstBalance` hits 0%, IOPS drops hard to baseline (300 IOPS for 100 GiB), causing long stalls and rising `VolumeQueueLength`.
- EBS I/O accounting unit: up to 256 KiB per I/O operation (writes/reads larger than 256 KiB split into multiple IOPS; small 4-16 KiB random I/Os each consume 1 full IOPS credit).
- `gp2` throughput caps: <=170 GiB capped at 128 MiB/s; 170-334 GiB bursts up to 250 MiB/s; >=334 GiB capped at 250 MiB/s.
- Linux cloud VM hazards on `gp2` / container environments:
  - File-backed `mmap` without `mlock` (`LoadMode::FromFile` with `lock_memory = false`): page-cache eviction during 100M-row scans or spills causes clean executable pages to suffer major page faults on `gp2` when hot queries jump into JIT code.
  - Uncoalesced per-compile `fdatasync` / `fsync` + double `sync_all` (`create_preallocated`) burns burst credits rapidly and stalls `run_job`.
  - Uncharged intermediate heap buffers (`ExternalSort::spill_current_run` creating an uncharged `Vec::new()`) inside cgroup v2 containers push total RSS + page cache into cgroup `memory.max` OOM-kills.
  - VM CPU steal / hypervisor preemptions during `rdtsc` sampling inflate `sampled_cycles` arbitrarily unless clamped.

Critique / relevance to SAGAX:
- Directly drives Section 3.5 ("Cloud Infrastructure and `gp2` Disk Stall Resilience"): `Copied` / `mlock` default for cloud, coalesced group-commit `min_sync_interval_ms` with IOPS backoff, streaming 256 KiB-1 MiB aligned compressed spill buffers charged to `Ledger`, optional async `Step::NeedSpill` / `prefetch_spill`, cgroup headroom (`<= 70-80%`), and `rdtsc` outlier clamping.
