# Back the 1 TiB KV-offload tier with shmem hugepages (revisit)

**Status:** untested (parked for revisit) · **Priority:** P3 · **Lever:** node VM knob (`shmem_enabled`) + pod restart

**Evidence:** `../docs/fragmentation-2026-12-26.md`, `../docs/fragmentation-2026-12-27.md`, `../docs/fragmentation-2026-12-27-12z.md`, `../docs/fragmentation-2026-12-27-1454z.md`, `../docs/node1-direct-reclaim-2026-12-27.md`, `../docs/restart-teardown-hypothesis-2026-12-27.md`; `../README.md` -> "Boot stalls: KFD workqueue wedge"

## Hypothesis

The 1 TiB host KV-offload tier is 8 x 128 GiB shared anonymous mappings
(`rw-s /dev/zero (deleted)`, `Pss == Rss == 128 GiB`) with `ShmemHugePages: 0`
and `MMUPageSize: 4 kB`. That is not because the buddy allocator is fragmented
(2026-12-27 12:20Z: 91.8-91.9% of MemFree in blocks >= 2 MiB, `compact_*` 0,
THP fault fallback 0; was 95.4% earlier that day) but because the node's
`/sys/kernel/mm/transparent_hugepage/shmem_enabled` is `[never]`. The
`/dev/zero (deleted)` name plus `Rss == Pss` is the signature of
`MAP_SHARED | MAP_ANONYMOUS`: Linux backs each mapping with an internal shmem
inode (`shmem_zero_setup`), not a named `/dev/shm/vllm_offload` file. The tier
is therefore ~268M 4 KiB pages (268,435,456 total; ~524k 2 MiB pages), with
~2.2 GiB of PTEs (~284-289 MB VmPTE per worker).

If shmem THP were enabled before the region is created, pin/unpin, page-table
setup and teardown of 1 TiB could do 512x fewer page operations. That could
shrink the KFD workqueue wedge at the next `kfd_open` after a pod teardown
(kfd_open -> kfd_create_process -> __flush_workqueue), and/or the page-table
and GUP cost. A secondary, unmeasured effect is CPU TLB pressure during
host-tier KV copies. This is a teardown-work hypothesis; the mechanism is not
shown.

## Experiment

1. Record baseline first: current `shmem_enabled`, `ShmemHugePages` /
   `ShmemPmdMapped`, `PageTables`, per-worker VmPTE and smaps of the 128 GiB
   mapping, KFD `evicted_ms`, dmesg hung-task lines, and the boot-stall
   episodes (6m51s-22m39s across four episodes).
2. Check how to set it: a node-side write to
   `/sys/kernel/mm/transparent_hugepage/shmem_enabled` from `oc debug node`.
   It is not persisted across a node reboot, so a reboot-surviving test needs
   a MachineConfig (systemd unit/udev rule). Read the knob back before
   restarting anything.
3. One arm on node2 only: `within_size` (or `always` if within_size never
   allocates), then restart the pod. Confirm `ShmemHugePages` > 0,
   `ShmemPmdMapped` > 0, PageTables/VmPTE down ~512x for the tier, and the
   offload pool still ~1 TiB (1024 GiB) and functional.
4. Compare teardown / next boot: dmesg hung_task and kfd_create_process
   timing, time to first `tp:0` after apply, `evicted_ms`. Verify the AMDGPU
   `pin_user_pages` path pins the 2 MiB shmem folios (no pin failure in dmesg,
   `evicted_ms` stays 0) and run the 1M needle and a host-tier hit check before
   calling it good.
5. Rollback: set `shmem_enabled=never` again, restart, confirm 4 KiB backing
   is back. Do not combine with the P1 flag arms.

## Pass criteria

- tier still maps 1024 GiB and the host prefix cache works (hit + lookup)
- shmem THP actually used (`ShmemHugePages` > 0, `ShmemPmdMapped` > 0)
- PageTables / VmPTE fall roughly 512x for the mappings
- no new khugepaged/SVM hang, OOM or GPU fault; boot stall no worse (ideally
  shorter or absent)
- correctness tests pass: 1M needle, tool call, decode speed

## Notes

- **Scope of the baseline:** the three host-memory checks on 12-26/12-27 are
  steady-state buddy snapshots; they do not test Carbon's 4 KiB shmem
  restart-teardown hypothesis (large page count makes GPU relinquish/reacquire
  slow) or the shmem-THP intervention. That hypothesis is still open (see
  `../docs/restart-teardown-hypothesis-2026-12-27.md`) and needs the planned
  within_size/always arm on a restart before this lever can be judged.
- Per-node VM policy, not a vLLM flag. The 128 GiB mapping comes from
  `SharedOffloadRegion`; vLLM does not call `MADV_HUGEPAGE` on it (grep
  2026-12-26).
- **Risk:** the AMD kernel team recommends THP=never on MI300 because of
  khugepaged/SVM deadlocks (GPU-2619, Slack #accel-amd-kernel-team
  2025-12-10). This arm deliberately overrides the shmem side of that; node2
  is a lab node, capture forensics first. Do not touch both nodes.
- `shmem_enabled=[never]` was measured on this RHCOS node on both 12-26 and
  12-27. It is the kernel/RHCOS default here, not something changed by vLLM.
- `iommu=pt` is not a lever here: `/sys/kernel/iommu_groups` and
  `/sys/class/iommu` are empty, so no DMA-remapping domain is active and no
  IOTLB shootdown path is in play. Adding `iommu=pt` would be a no-op unless
  IOMMU is enabled in firmware first. That also rules out IOTLB teardown as a
  factor in the 20:46:02Z `kfd_create_process` stall.
- Timing: candidate for the next already-planned maintenance bounce; do not
  spend a fresh restart on it. Prefer `within_size` first - the tier is one
  128 GiB shared mapping, so THP can be used within it without over-allocating
  small `/dev/shm` files. Verify how AMDGPU `pin_user_pages` handles compound
  shmem folios on this RHCOS kernel before trusting the arm.
- Drift accounting from the 2026-12-27 re-check: the order-10 drop (~6.4 GiB)
  is accounted for by consumption - `AnonHugePages` +5.9 GiB (16.8 -> 22.7
  GiB, +23.3k THP faults) and Shmem +0.5 GiB - not progressive fragmentation.
  The sub-2 MiB free pool grew to ~6.7 GiB with `compact_*` still 0 because
  ~138 GiB of high-order free sits well above the zone watermarks.
- Follow-up 12:20-12:21Z after the P1 rollouts (gen29, 9h51m serving): the
  high-order pool shrank further to **32,032-32,036 order-10 blocks (125.1
  GiB)**; **91.8-91.9%** of MemFree is in >= 2 MiB blocks, sub-2 MiB free
  11.04-11.23 GiB, `AnonHugePages` 28.46-28.48 GiB (+5.76 GiB since 01:47),
  `Cached` +6.7 GiB, compaction and THP fallback still 0, MemAvailable
  855.93-856.09 GiB. Still no allocation-failure pressure, and the KV tier is
  still 4 KiB-backed by `shmem_enabled=[never]` (each worker has its 128 GiB
  `/dev/zero (deleted)` mapping, 4K page size, ShmemHugePages/PmdMapped 0,
  KFD evicted_ms 0). The high-order share has now fallen 98.5% -> 95.4% ->
  91.9% across three checks; **keep parked, keep watching, and re-check
  before a VM/THP change or after the next serving interval.** If the trend
  continues or compact/fallback counters become non-zero, that is the trigger
  to revisit. Details: `../docs/fragmentation-2026-12-27-12z.md`.
- Follow-up 14:54-14:58Z: node2 order-10 fell further to
  **30,920-30,933** (**121.15-121.21 GiB, 89.2-89.3%** of MemFree in
  >= 2 MiB), AnonHugePages 33.12 GiB, compaction/THP fallback 0 and KFD 0.
  Node1 (GLM-5.3) had only 463 order-10 blocks (4.5-4.6% in >= 2 MiB) and
  active failing compaction (242 stalls/fails in 476 s) but no THP fallback or
  KFD delta; GLM-5.3 was idle, so that is a shared-node/reclaim issue, not a
  traffic-driven result or the 1 TiB tier. Keep parked. Details:
  `../docs/fragmentation-2026-12-27-1454z.md`.
