#!/usr/bin/env python3
# Companion to docs/stats-recheck-2026-12-28.md. Usage: host_mem_analyze.py <snapshot-a> <snapshot-b> [label]
# Each snapshot dir holds ts, meminfo, vmstat, zoneinfo, buddyinfo, uptime and optionally nodemem-0/1.
"""Summarise paired /proc snapshots (a, b) captured through node-exporter.

Usage: analyze.py <snapshot-dir-a> <snapshot-dir-b> [<label>]
Reads vmstat, meminfo, buddyinfo, zoneinfo, uptime, nodemem-*, thp-*.
"""
import datetime
import sys
from pathlib import Path

GIB = 1024 ** 2  # kB per GiB
PG = 2 ** 18  # 4 KiB pages per GiB
VS = [
    "compact_stall", "compact_success", "compact_fail", "compact_migrate_scanned",
    "compact_free_scanned", "compact_isolated", "compact_daemon_wake", "compact_daemon_migrate_scanned",
    "pgmigrate_success", "pgmigrate_fail", "thp_fault_alloc", "thp_fault_fallback",
    "thp_collapse_alloc", "thp_collapse_alloc_failed", "thp_swpout", "thp_swpout_fallback",
    "allocstall_normal", "allocstall_movable", "allocstall_dma32",
    "pgscan_direct", "pgscan_direct_throttle", "pgsteal_direct", "pgscan_kswapd", "pgsteal_kswapd",
    "pgscan_khugepaged", "pswpin", "pswpout", "kswapd_low_wmark_hit_quickly", "kswapd_high_wmark_hit_quickly",
    "pageoutrun", "slabs_scanned", "drop_pagecache", "drop_slab", "oom_kill",
]
MI = ["MemTotal", "MemFree", "MemAvailable", "Cached", "Shmem", "AnonPages", "AnonHugePages",
      "ShmemHugePages", "Slab", "SReclaimable", "SUnreclaim", "KernelStack", "PageTables",
      "HugePages_Total", "HugePages_Free", "SwapTotal", "SwapFree", "Committed_AS"]


def kv(path, sep=None):
    out = {}
    for line in Path(path).read_text().splitlines():
        parts = line.replace(":", "").split()
        if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
            out[parts[0]] = int(parts[1])
    return out


def ts(d):
    t = Path(d, "ts").read_text().strip()
    return datetime.datetime.fromisoformat(t.replace("Z", "+00:00"))


def zones(d):
    """zone -> {'free','min','low','high','present','managed'} in pages."""
    out, cur = {}, None
    for raw in Path(d, "zoneinfo").read_text().splitlines():
        if raw.startswith("Node "):
            cur = " ".join(raw.replace(",", "").split())
            out[cur] = {}
        elif cur is not None:
            p = raw.split()
            if len(p) == 2 and p[0] in ("min", "low", "high", "present", "managed") and p[1].isdigit():
                out[cur][p[0]] = int(p[1])
            elif len(p) == 3 and p[0] == "pages" and p[1] == "free":
                out[cur]["free"] = int(p[2])
    return out


def buddy(d):
    """(node, zone) -> list of free block counts by order 0..10"""
    out = {}
    for line in Path(d, "buddyinfo").read_text().splitlines():
        head, _, nums = line.partition(" zone ")
        node = head.strip().rstrip(",").split()[-1]
        z = nums.split()
        zone = z[0]
        out[(int(node), zone)] = [int(x) for x in z[1:] if x.lstrip("-").isdigit()]
    return out


def high_order(b, min_order=9):
    """pages of order>=min_order free per (node, zone) and total free pages"""
    res = {}
    for (n, z), counts in b.items():
        res[(n, z)] = (
            sum(c << o for o, c in enumerate(counts) if o >= min_order),
            sum(c << o for o, c in enumerate(counts)),
        )
    return res


def nodemem(d):
    out = {}
    for p in sorted(Path(d).glob("nodemem-*")):
        for line in p.read_text().splitlines():
            t = line.split()
            if len(t) < 4 or t[0] != "Node":
                continue
            k, v = t[2].rstrip(":"), t[3]
            if v.isdigit():
                out[(p.name, k)] = int(v) // 4  # kB -> 4 KiB pages
    return out


def main():
    a, b = sys.argv[1], sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else ""
    win = (ts(b) - ts(a)).total_seconds()
    va, vb = kv(Path(a, "vmstat")), kv(Path(b, "vmstat"))
    print(f"== {label}: window {win:.0f}s  {ts(a):%H:%M:%SZ} -> {ts(b):%H:%M:%SZ}")
    print("uptime:", Path(b, "uptime").read_text().split()[0], "days=", round(float(Path(b, "uptime").read_text().split()[0]) / 86400, 1))
    for x in ("enabled", "defrag"):
        print(f"thp {x}: {Path(b, f'thp-{x}').read_text().strip()}")
    print("-- vmstat deltas (per 60s in brackets)")
    for k in VS:
        if k in vb:
            dv = vb[k] - va.get(k, 0)
            if dv or k in ("compact_stall", "compact_success", "compact_fail", "thp_fault_alloc", "thp_fault_fallback", "allocstall_normal", "pgscan_direct"):
                print(f"  {k:34s} {dv:12d}  [{dv * 60 / win:9.1f}]   total={vb[k]}")
    mb = kv(Path(b, "meminfo"))
    ma = kv(Path(a, "meminfo"))
    print("-- meminfo (GiB), delta over window")
    for k in MI:
        if k in mb:
            print(f"  {k:18s} {mb[k] / GIB:9.2f}   d={(mb[k] - ma.get(k, mb[k])) / GIB:+8.2f}")
    print("-- zones: free vs high watermark (GiB), order-9+ free (GiB), share")
    h = high_order(buddy(b)); zz = zones(b)
    for (n, zname), _ in sorted(buddy(b).items()):
        v = zz.get(f"Node {n} zone {zname}", {})
        ho, tot = h[(n, zname)]
        print(f"  node{n} {zname:6s} free={v.get('free', 0) / PG:7.2f} high={v.get('high', 0) / PG:6.2f} managed={v.get('managed', 0) / PG:7.2f} "
              f"| >=64K(o7+)={high_order(buddy(b), 7)[(n, zname)][0] / PG:6.2f} >=2M(o9+)={ho / PG:6.3f} buddy_total={tot / PG:7.2f} share={100 * ho / tot if tot else 0:5.2f}%")
    print("-- order-9 / order-10 free blocks per zone")
    bb = buddy(b)
    for (n, z), c in sorted(bb.items()):
        print(f"  node{n} {z:7s} o9={c[9]:6d} o10={c[10]:6d}")
    nm = nodemem(b)
    print("-- per-NUMA counters (GiB)")
    for k in ("MemUsed", "MemFree", "FilePages", "Shmem", "AnonPages", "Slab", "SReclaimable", "SUnreclaim", "KernelStack", "PageTables", "KReclaimable", "AnonHugePages", "ShmemHugePages"):
        row = [nm.get((f"nodemem-{i}", k)) for i in (0, 1)]
        if any(row):
            print(f"  {k:16s} " + "  ".join(f"node{i}={(row[i] or 0) / PG:8.2f}" for i in (0, 1)))


if __name__ == "__main__":
    main()