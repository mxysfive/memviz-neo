"""Build one allocator observer against the active PyTorch installation."""
import ctypes
import functools
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


@functools.lru_cache(None)
def load(backend):
    import fcntl
    import torch

    source = Path(__file__).with_suffix(".cpp")
    root = Path(torch.__file__).resolve().parent
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    includes = [root / "include", root / "include/torch/csrc/api/include"]
    libraries = [root / "lib"]
    flags = []
    if backend == "npu":
        import torch_npu
        npu = Path(torch_npu.__file__).resolve().parent
        includes += [npu / "include", npu / "include/third_party/acl/inc"]
        if os.getenv("ASCEND_HOME_PATH"):
            includes.append(Path(os.environ["ASCEND_HOME_PATH"]) / "include")
        libraries.append(npu / "lib")
        flags += ["-DMEMVIZ_NPU", "-ltorch_npu"]
        version = torch_npu.__version__
    else:
        from torch.utils.cpp_extension import include_paths
        includes += [Path(p) for p in include_paths("cuda")]
        flags += ["-lc10_cuda"]
        version = torch.version.cuda

    command = shlex.split(os.getenv("CXX", "c++")) + [
        "-O2", "-shared", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        *(f"-I{p}" for p in includes), *(f"-L{p}" for p in libraries),
        str(source), *flags, "-lc10",
    ]
    key = hashlib.sha256(source.read_bytes() + repr((torch.__version__, version, command)).encode()).hexdigest()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "memviz_neo"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    binary = cache / f"{key}.so"
    # torchrun ranks on the same host share the build. Publish atomically.
    with (cache / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                output = Path(tmp) / "cursor.so"
                build = subprocess.run(command + ["-o", str(output)], capture_output=True, text=True)
                if build.returncode:
                    raise RuntimeError(build.stderr[-1200:])
                output.replace(binary)
    lib = ctypes.CDLL(str(binary))
    lib.read_cursor.restype = ctypes.c_uint64
    lib.stop_cursor.restype = None
    return lib
