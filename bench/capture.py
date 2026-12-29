"""Run in separate processes for baseline (v0.2.0) and candidate."""
import argparse
import pickle
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

import torch
from memviz_neo import MemoryCapture

p = argparse.ArgumentParser()
p.add_argument("--backend", default="npu", choices=["npu", "cuda"])
p.add_argument("--mode", choices=["snapshot", "tracker"])
p.add_argument("--count", type=int, default=256)
p.add_argument("--repeat", type=int, default=3)
p.add_argument("--device", type=int, default=0)
args = p.parse_args()
if args.backend == "npu":
    import torch_npu
device = getattr(torch, args.backend)
device.set_device(args.device)


def allocate():
    for _ in range(4):
        x = torch.empty(256, device=args.backend)
        del x


def measure(path, count):
    options = {"mode": args.mode} if args.mode else {}
    begin = perf_counter()
    with MemoryCapture(path, backend=args.backend, max_entries=200_000, **options) as cap:
        for _ in range(128):
            allocate()
        t0 = perf_counter()
        for i in range(count):
            with cap.region(f"layer.{i}"):
                allocate()
        marked = perf_counter() - t0
    total = perf_counter() - begin
    snapshot = pickle.loads(path.read_bytes())
    events = snapshot["device_traces"][args.device]
    ranges = snapshot["memviz_ranges"]
    assert len(ranges) == count
    if args.backend == "npu" and "time_us" not in events[0]:
        indexed = [e for e in events if "addr" in e]
        for i, r in enumerate(ranges):
            assert r["name"] == f"layer.{i}"
            segment = indexed[r["start"]:r["end"] + 1]
            assert [e["action"] for e in segment] == ["alloc", "free_requested", "free_completed"] * 4
    return marked * 1000, total * 1000


with tempfile.TemporaryDirectory() as tmp:
    file = Path(tmp) / "snapshot.pickle"
    print("warmup (2 ranges, includes setup)", measure(file, 2), flush=True)
    times = [measure(file, args.count) for _ in range(args.repeat)]
    print(args, times, "median ms (instrumented loop, entire capture)",
          [statistics.median(col) for col in zip(*times)], flush=True)
