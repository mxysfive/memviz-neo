import io
import json
import os
import pickle
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from memviz_neo import MemoryCapture, serve


class CaptureTests(unittest.TestCase):
    def capture(self, backend, limit=100):
        events = []
        memory = Mock()
        memory._snapshot.side_effect = lambda: {"device_traces": [[], list(events)]}
        device = SimpleNamespace(memory=memory, current_device=lambda: 1)
        modules = {"torch": SimpleNamespace(cuda=device),
                   "torch_npu": SimpleNamespace(npu=device),
                   "torch.profiler": SimpleNamespace(record_function=lambda name: nullcontext())}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            path = Path(tmp) / "rank1.pickle"
            with self.assertRaisesRegex(RuntimeError, "end step"):
                with MemoryCapture(path, backend=backend, max_entries=limit, mode="snapshot") as cap:
                    for name in ["forward", "backward"]:
                        with cap.region(name):
                            for _ in range(2):
                                ev = {"action": "alloc", "addr": len(events), "size": 1024}
                                if backend == "cuda":
                                    ev["time_us"] = 10 + len(events)
                                events.append(ev)
                    raise RuntimeError("end step")
            memory._record_memory_history.assert_called_with(enabled=None)
            return pickle.loads(path.read_bytes())

    def test_npu(self):
        self.assertEqual(self.capture("npu")["memviz_ranges"][1],
                         {"name": "backward", "start": 2, "end": 3})

    def test_cuda(self):
        self.assertEqual(self.capture("cuda")["memviz_ranges"][0],
                         {"name": "forward", "start": 10, "end": 11})

    def test_wrapped(self):
        with self.assertWarns(UserWarning):
            self.assertNotIn("memviz_ranges", self.capture("npu", 4))

    def test_tracker(self):
        events = []
        memory = Mock()
        memory._snapshot.side_effect = lambda: {"device_traces": [list(events)]}
        lib = Mock()
        lib.start_cursor.return_value = 0
        lib.read_cursor.side_effect = lambda: sum(e["action"] != "snapshot" for e in events)
        device = SimpleNamespace(memory=memory, current_device=lambda: 0)
        modules = {"torch": SimpleNamespace(cuda=device),
                   "torch.profiler": SimpleNamespace(record_function=lambda name: nullcontext())}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), \
                patch("memviz_neo.cursor.load", return_value=lib):
            path = Path(tmp) / "rank0.pickle"
            with MemoryCapture(path, backend="cuda", mode="tracker") as cap:
                with self.assertRaises(RuntimeError):
                    with MemoryCapture(path, backend="cuda"):
                        pass
                with cap.region("outer"):
                    events.append({"action":"alloc", "addr":1, "size":128})
                    events.append({"action":"snapshot", "addr":0})
                    with cap.region("inner"):
                        events.append({"action":"alloc", "addr":2, "size":256})
                    with cap.region("empty"):
                        pass
            memory._snapshot.assert_called_once()
            lib.stop_cursor.assert_called_once()
            data = pickle.loads(path.read_bytes())
            self.assertEqual(data["memviz_ranges"], [
                {"name":"outer", "start":0, "end":2},
                {"name":"inner", "start":2, "end":2}])
            summary = json.loads(data["memviz_summary_v1"])
            self.assertEqual(int(summary["bytes"]), path.stat().st_size)
            self.assertEqual([r["volume"] for r in summary["ranges"]], [384, 256])
            lib.read_cursor.side_effect = lambda: 0
            with self.assertWarnsRegex(UserWarning, "cursor mismatch"):
                with MemoryCapture(path, backend="cuda", mode="tracker"):
                    pass
            self.assertNotIn("memviz_ranges", pickle.loads(path.read_bytes()))

    def test_summary_orphans_and_reuse(self):
        from memviz_neo.summary import summarize
        snapshot = {
            "segments": [{"total_size":1024, "active_size":32, "allocated_size":32,
                          "segment_type":"small", "blocks":[{"state":"active_allocated", "size":32}]}],
            "device_traces": [[{"action":action, "addr":0, "size":size, "time_us":t}
                               for t, action, size in [(1,"free_completed",64),(2,"alloc",96),
                                                       (3,"free_completed",96),(3,"alloc",32)]]],
            "memviz_ranges":[{"name":"a", "start":2, "end":3}]}
        summary = summarize(snapshot)
        self.assertEqual((summary["baseline"],summary["peak_bytes"]), (0,96))
        self.assertEqual(summary["ranges"][0]["volume"], 128)


class AnalysisTests(unittest.TestCase):
    def test_protocols(self):
        cases = [
            ("openai", "/responses", {"output": [{"content": [{"type": "output_text", "text": "ok"}]}]}),
            ("anthropic", "/messages", {"content": [{"type": "text", "text": "ok"}]}),
            ("deepseek", "/chat/completions", {"choices": [{"message": {"content": "ok"}}]}),
        ]
        for name, path, payload in cases:
            with self.subTest(name=name), patch.dict(os.environ, {name.upper()+"_API_KEY": "test"}), \
                    patch.object(serve, "urlopen", return_value=io.BytesIO(json.dumps(payload).encode())) as mock:
                self.assertEqual(serve.analyze(name, "question", {"rank": 7}), "ok")
                request = mock.call_args.args[0]
                self.assertTrue(request.full_url.endswith(path))
                self.assertIn(b"question", request.data)
                self.assertNotIn(b"Bearer test", request.data)
                auth = "X-api-key" if name == "anthropic" else "Authorization"
                self.assertTrue(request.get_header(auth).endswith("test"))

    def test_cli(self):
        def run(cmd, **opts):
            self.assertIn("analyze", opts["input"])
            self.assertNotIn("OPENAI_API_KEY", opts["env"])
            self.assertNotIn("analyze", cmd)
            if cmd[0] == "codex":
                self.assertIn("read-only", cmd)
                (Path(opts["cwd"]) / "answer.txt").write_text("ok")
            else:
                self.assertIn("--tools", cmd)
            return SimpleNamespace(returncode=0, stdout="ok")
        with patch.object(serve.subprocess, "run", side_effect=run):
            for name in ("codex", "claude"):
                self.assertEqual(serve.analyze(name, "analyze", {}), "ok")

    def test_unknown_provider(self):
        with self.assertRaises(ValueError):
            serve.analyze("anything", "analyze", {})


class ServerTests(unittest.TestCase):
    def test_local_session(self):
        import threading
        from http.client import HTTPConnection

        with serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.Viewer) as server:
            server.session = "session-token"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = server.server_port
                origin = f"http://127.0.0.1:{port}"
                for site, token, status in [(origin, "", 403), ("http://example.org", server.session, 403),
                                            (origin, server.session, 200)]:
                    with patch.object(serve, "analyze", return_value="ok") as analyze:
                        conn = HTTPConnection("127.0.0.1", port, timeout=3)
                        data = {"provider": "codex", "question": "why", "report": {}}
                        conn.request("POST", "/api/analyze", json.dumps(data), {
                            "Origin": site, "X-Memviz-Session": token, "Content-Type": "application/json",
                        })
                        res = conn.getresponse()
                        self.assertEqual(res.status, status)
                        self.assertEqual(analyze.call_count, int(status == 200))
                        res.read()
                        conn.close()
            finally:
                server.shutdown()
                thread.join()
