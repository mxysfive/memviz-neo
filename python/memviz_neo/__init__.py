"""Capture native allocator snapshots without importing torch in the viewer."""
import os
import threading
import warnings
from contextlib import contextmanager
from pathlib import Path

_recorder = threading.Lock()


class MemoryCapture:
    """Own the process-wide history recorder for one training window.

    mode='tracker' requires the C++ event cursor. 'auto' falls back to
    snapshots at each boundary. Use 'snapshot' for compatibility checks.
    """

    def __init__(self, path=None, *, backend=None, max_entries=100_000, mode="auto"):
        self.path = Path(path or f"rank{os.getenv('RANK', '0')}.pickle")
        if mode not in ("auto", "tracker", "snapshot"):
            raise ValueError("Expected auto, tracker or snapshot")
        self.mode = mode
        self.backend = backend
        self.max_entries = max_entries
        self.active = False

    def __enter__(self):
        import torch
        from torch.profiler import record_function
        if not _recorder.acquire(blocking=False):
            raise RuntimeError("Capture already running")
        self.cursor = None
        try:
            self.record_function = record_function
            backend = self.backend or ("cuda" if torch.cuda.is_available() else "npu")
            if backend == "npu":
                import torch_npu
                device = torch_npu.npu
            elif backend == "cuda":
                device = torch.cuda
            else:
                raise ValueError("Expected cuda or npu")
            self.index = device.current_device()
            self.memory = device.memory
            self.ranges = []
            if self.mode != "snapshot":
                try:
                    from .cursor import load
                    lib = load(backend)
                    if lib.start_cursor(self.index):
                        raise RuntimeError("Allocator rejected trace tracker")
                    self.cursor = lib
                except (ImportError, AttributeError, OSError, RuntimeError) as err:
                    if self.mode == "tracker":
                        raise
                    warnings.warn(f"Using slower snapshot boundaries: {err}")
            self.position = self.cursor.read_cursor if self.cursor else self._snapshot_position
            self.memory._record_memory_history(enabled="all", stacks="python",
                                               max_entries=self.max_entries)
            self.active = True
            return self
        except BaseException:
            self._release()
            raise

    def _release(self):
        self.active = False
        if self.cursor:
            self.cursor.stop_cursor()
        _recorder.release()

    def _events(self, snapshot):
        traces = snapshot["device_traces"]
        return traces[self.index] if self.index < len(traces) else []

    def _snapshot_position(self):
        return len(self._events(self.memory._snapshot()))

    def _begin(self, name):
        if not self.active:
            raise RuntimeError("Use region inside a MemoryCapture context")
        marker = [name, self.position(), None]
        self.ranges.append(marker)
        return marker

    @contextmanager
    def region(self, name):
        """Emit a PyTorch profiler range and bind it to allocator events."""
        marker = self._begin(name)
        with self.record_function(name):
            try:
                yield
            finally:
                marker[2] = self.position()

    @contextmanager
    def modules(self, model, *, include=None, backward=True):
        """Trace selected named modules, including repeated invocations.

        include(name, module) filters submodules. Full backward hooks follow
        PyTorch's view/in-place constraints. No graph or tensor is retained.
        """
        if not self.active:
            raise RuntimeError("Use modules inside a MemoryCapture context")
        handles = []

        def attach(name, before, after, **kwargs):
            pending = []

            def enter(*_):
                pending.append(self._begin(name))

            def leave(*_):
                if pending:
                    pending.pop()[2] = self.position()

            handles.append(before(enter))
            handles.append(after(leave, **kwargs))

        try:
            for name, module in model.named_modules():
                if not name or (include and not include(name, module)):
                    continue
                attach(f"Forward · {name}", module.register_forward_pre_hook,
                       module.register_forward_hook, always_call=True)
                if backward:
                    attach(f"Backward · {name}", module.register_full_backward_pre_hook,
                           module.register_full_backward_hook)
            yield
        finally:
            for handle in handles:
                handle.remove()

    def _annotate(self, snapshot, expected):
        from bisect import bisect_left
        events = self._events(snapshot)
        if len(events) >= self.max_entries:
            warnings.warn("History may have wrapped. Skipping ranges. Increase max_entries.")
            return
        traces = snapshot["device_traces"]
        ordinal = any("time_us" not in e for dev in traces for e in dev if "addr" in e)
        offset = sum("addr" in e for dev in traces[:self.index] for e in dev)
        # Native callbacks count real events only. Snapshot markers can be
        # present in the serialized trace and still occupy viewer coordinates.
        indices, positions = [], []
        count = 0
        for event in events:
            skip = event["action"] in ("snapshot", "workspace_snapshot")
            if "addr" in event:
                if not skip:
                    indices.append(count)
                    positions.append(offset if ordinal else event["time_us"])
                offset += 1
            if not self.cursor or not skip:
                count += 1
        if self.cursor and expected != count:
            msg = f"Trace cursor mismatch ({expected} vs {count}). Retry with mode='snapshot'."
            warnings.warn(msg)
            return
        annotations = []
        for name, start, end in self.ranges:
            if end is None or start >= end:
                continue
            lo = bisect_left(indices, start)
            hi = bisect_left(indices, end)
            if lo < hi:
                annotations.append(dict(name=name, start=positions[lo], end=positions[hi-1]))
        snapshot["memviz_ranges"] = annotations

    def __exit__(self, exc_type, exc, tb):
        try:
            try:
                expected = self.position() if self.cursor else None
                snapshot = self.memory._snapshot()
            finally:
                self.memory._record_memory_history(enabled=None)
        finally:
            self._release()
        self._annotate(snapshot, expected)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        from .summary import dump
        with self.path.open("w+b") as stream:
            dump(snapshot, stream)
