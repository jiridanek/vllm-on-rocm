# Back the 1 TiB KV-offload tier with shmem hugepages (revisit)

**Status:** untested (parked for revisit) · **Priority:** P3 · **Lever:** node VM knob (`shmem_enabled`) + pod restart

**Evidence:** `../docs/fragmentation-2026-12-26.md`, `../docs/fragmentation-2026-12-27.md`; `../README.md` -> "Boot stalls: KFD workqueue wedge"

## Hypothesis

The 1 TiB host KV-offload tier is 8 x 128 GiB shared anonymous mappings
(`rw-s /dev/zero (deleted)`, `Pss == Rss == 128 GiB`) with `ShmemHugePages: 0`
and `MMUPageSize: 4 kB`. That is not because the buddy allocator is fragmented
(2026-12-27: 95.4% of MemFree in blocks >= 2 MiB, `compact_*` 0, THP fault
fallback 0) but because the node's
`/sys/kernel/mm/transparent_hugepage/shmem_enabled` is `[never]`. The tier is
therefore ~268M 4 KiB pages (vs ~524k 2 MiB pages), with ~2.2 GiB of PTEs
(~284-289 MB VmPTE per worker).

If shmem THP were enabled before the region is created, pin/unpin, page-table
setup and teardown of 1 TiB could do 512x fewer page operations. That could
shrink the KFD workqueue wedge at the next `kfd_open` after a pod teardown
(kfd_open -> kfd_create_process -> __flush_workqueue), and/or the page-table
and GUP cost. This is a teardown-work hypothesis; the mechanism is not shown.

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
   timing, time to first `tp:0` after apply, `evicted_ms`. Run the 1M needle
   and a host-tier hit check before calling it good.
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

- Per-node VM policy, not a vLLM flag. The 128 GiB mapping comes from
  `SharedOffloadRegion`; vLLM does not call `MADV_HUGEPAGE` on it (grep
  2026-12-26).
- **Risk:** the AMD kernel team recommends THP=never on MI300 because of
  khugepaged/SVM deadlocks (GPU-2619, Slack #accel-amd-kernel-team
  2025-12-10). This arm deliberately overrides the shmem side of that; node2
  is a lab node, capture forensics first. Do not touch both nodes.
- `shmem_enabled=[never]` was measured on this RHCOS node on both 12-26 and
  12-27. It is the kernel/RHCOS default here, not something changed by vLLM.
- The 2026-12-27 re-check also saw order-10 free blocks down 6.4 GiB
  (98.5% -> 95.4% of MemFree in >= 2 MiB). That is mild drift, not pressure;
  revisit if a later check shows the high-order pool shrinking further.
