"""Optional plain JSON overview in the first field of a native pickle."""
from bisect import bisect_left, bisect_right
import json
import pickle


def summarize(snapshot):
    segments = snapshot.get("segments", [])
    blocks = [b for s in segments for b in s["blocks"]]
    active = sum(b["size"] for b in blocks if b["state"] == "active_allocated")
    config = snapshot.get("allocator_settings", {})

    traces = snapshot["device_traces"]
    # Preserve the viewer's device ordering, including stable timestamp ties.
    events = [(i, e) for i, dev in enumerate(traces) for e in dev if "addr" in e]
    ordinal = any("time_us" not in e for _, e in events)
    if not ordinal:
        events.sort(key=lambda pair: pair[1]["time_us"])
    pending = {}
    running = peak = orphan = volume = 0
    alloc_times, prefix = [], [0]
    for index, (device, e) in enumerate(events):
        action = e["action"]
        if action == "alloc":
            size = e.get("size", 0)
            pending[device, e["addr"]] = size
            running += size
            peak = max(peak, running)
            volume += size
            alloc_times.append(index if ordinal else e["time_us"])
            prefix.append(volume)
        elif action == "free_completed":
            size = pending.pop((device, e["addr"]), None)
            if size is None:
                size = e.get("size", 0)
                orphan += size
            running -= size
    initial = max(0, active - running)
    ranges = []
    for r in snapshot.get("memviz_ranges", []):
        lo = bisect_left(alloc_times, r["start"])
        hi = bisect_right(alloc_times, r["end"])
        ranges.append(dict(r, volume=prefix[hi] - prefix[lo]))

    return dict(
        total_reserved=sum(s["total_size"] for s in segments),
        small_reserved=sum(s["total_size"] for s in segments if s["segment_type"] == "small"),
        large_reserved=sum(s["total_size"] for s in segments if s["segment_type"] == "large"),
        total_allocated=sum(s["allocated_size"] for s in segments),
        total_active=sum(s["active_size"] for s in segments),
        segment_count=len(segments), block_count=len(blocks), active_bytes=active,
        inactive_bytes=sum(b["size"] for b in blocks if b["state"] == "inactive"),
        baseline=max(0, initial - orphan), peak_bytes=initial + peak,
        alloc_conf=config.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        expandable_segments=config.get("expandable_segments", False),
        max_split_size=config.get("max_split_size", 0),
        gc_threshold=config.get("garbage_collection_threshold", 0), ranges=ranges,
    )


def dump(snapshot, stream):
    # A regular protocol-4 dict, no custom pickle opcodes or sidecars.
    # Patch the fixed-width size after STOP so partial files miss the fast path.
    key = "memviz_summary_v1"
    header = json.dumps({"bytes": "000000000000", **summarize(snapshot)},
                        separators=(",", ":"), allow_nan=False)
    payload = {key: header, **snapshot}
    payload[key] = header
    pickle.dump(payload, stream, protocol=4)
    size = stream.tell()
    stream.seek(0)
    pos = stream.read(128).find(b'{"bytes":"000000000000"')
    if pos != -1 and size < 10**12:
        stream.seek(pos + len(b'{"bytes":"'))
        stream.write(f"{size:012d}".encode())
    stream.seek(size)
