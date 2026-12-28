"""Capture native allocator snapshots without importing torch in the viewer."""
import os
import pickle
import warnings
from contextlib import contextmanager
from pathlib import Path


class MemoryCapture:
    """Own the process-wide memory history recorder for one training window.

    Each range boundary takes a snapshot. Use coarse training stages and a
    bounded number of steps. Memory history is shared by all threads.
    """

    def __init__(self, path=None, *, backend=None, max_entries=100_000):
        self.path = Path(path or f"rank{os.getenv('RANK', '0')}.pickle")
        self.backend = backend
        self.max_entries = max_entries
        self.active = False

    def __enter__(self):
        import torch
        if self.active:
            raise RuntimeError("Capture already running")
        if self.backend == "npu" or (not self.backend and not torch.cuda.is_available()):
            import torch_npu
            device = torch_npu.npu
        elif self.backend in (None, "cuda"):
            device = torch.cuda
        else:
            raise ValueError("Expected cuda or npu")
        self.index = device.current_device()
        self.memory = device.memory
        self.ranges = []
        self.memory._record_memory_history(enabled="all", stacks="python",
                                           max_entries=self.max_entries)
        self.active = True
        return self

    def _events(self, snapshot):
        traces = snapshot["device_traces"]
        return traces[self.index] if self.index < len(traces) else []

    @contextmanager
    def region(self, name):
        """Emit a PyTorch profiler range and bind it to allocator events."""
        from torch.profiler import record_function
        if not self.active:
            raise RuntimeError("Use region inside a MemoryCapture context")
        start = len(self._events(self.memory._snapshot()))
        with record_function(name):
            try:
                yield
            finally:
                end = len(self._events(self.memory._snapshot()))
                self.ranges.append((name, start, end))

    def __exit__(self, exc_type, exc, tb):
        try:
            snapshot = self.memory._snapshot()
        finally:
            self.active = False
            self.memory._record_memory_history(enabled=None)
        events = self._events(snapshot)
        if len(events) >= self.max_entries:
            warnings.warn("History may have wrapped. Skipping ranges. Increase max_entries.")
        else:
            # Use the same axis as the viewer, including the fallback for
            # traces with missing timestamps and flattened multi-device traces.
            traces = snapshot["device_traces"]
            ordinal = any("time_us" not in e for dev in traces for e in dev if "addr" in e)
            offset = sum("addr" in e for dev in traces[:self.index] for e in dev)
            positions = {}
            for i, event in enumerate(events):
                if "addr" in event:
                    positions[i] = offset if ordinal else event["time_us"]
                    offset += 1
            annotations = []
            for name, start, end in sorted(self.ranges, key=lambda r: r[1]):
                times = [positions[i] for i in range(start, end)
                         if i in positions and events[i]["action"] != "snapshot"]
                if times:
                    annotations.append(dict(name=name, start=min(times), end=max(times)))
            snapshot["memviz_ranges"] = annotations
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as stream:
            pickle.dump(snapshot, stream, protocol=4)
