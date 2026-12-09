# SUMMARY-aws-ebs-gp2-and-cloud-stalls

Claim: AWS EBS `gp2` volumes throttle to 3 IOPS/GiB (e.g., 300 IOPS on 100 GiB) and 128-250 MiB/s after burst credits deplete, turning uncoalesced `fsync`s, major `mmap` page faults, and small synchronous spills into multi-hundred-millisecond query stalls.

Method: Official AWS EBS `gp2` IOPS/throughput/credit specifications mapped against Linux page-cache, cgroup v2, and hypervisor `rdtsc` mechanics.

Result: EBS charges 1 IOPS per <=256 KiB operation; small random I/Os exhaust burst credits quickly; `mmap` executable pages without `mlock` or `Copied` fault onto throttled disks under memory pressure; uncharged `Vec` spill serialization risks cgroup OOM-kills.

Evidence tier: 1 (official AWS EBS documentation).

Performance: 256 KiB-1 MiB aligned compressed streaming spills cut EBS IOPS/bytes 2x-5x; coalesced `.sgax` group-commit and `Copied`/`mlock` code eliminate worker stalls completely.

Correctness: Async spill/group-commit must preserve `.sgax` torn-write crash durability and `Ledger` invariants.

Relevance: Defines all 6 cloud/`gp2` stall protections in Section 3.5 and Phases 5 & 6.
