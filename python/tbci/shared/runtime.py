"""Process-level resource budgeting and optional BLAS thread limits.

Runtime dependencies stay standard library plus NumPy. BLAS thread control is a
best-effort optional path: when ``threadpoolctl`` is importable the context
manager limits OpenBLAS/MKL/Accelerate pools for the enclosed block; otherwise
it is a no-op and callers should not assume NumPy has a per-call thread knob.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import sys


def parse_bytes(value):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("memory limit must be a byte count or size string")
    if isinstance(value, (int, float)):
        if value <= 0:
            raise ValueError("memory limit must be positive")
        return int(value)
    text = str(value).strip().lower().replace("_", "")
    units = {
        "": 1, "b": 1,
        "kb": 1024, "k": 1024, "kib": 1024,
        "mb": 1024 ** 2, "m": 1024 ** 2, "mib": 1024 ** 2,
        "gb": 1024 ** 3, "g": 1024 ** 3, "gib": 1024 ** 3,
        "tb": 1024 ** 4, "t": 1024 ** 4, "tib": 1024 ** 4,
    }
    if text:
        try:
            number = float(text)
        except ValueError:
            number = None
        if number is not None:
            if not math.isfinite(number) or number <= 0:
                raise ValueError("memory limit must be positive")
            return max(1, int(number))
    for suffix in sorted(units, key=len, reverse=True):
        if suffix and text.endswith(suffix):
            number = text[:-len(suffix)].strip()
            if number:
                return max(1, int(float(number) * units[suffix]))
    raise ValueError("cannot parse memory size %r" % (value,))


def available_memory_bytes():
    """Return available physical memory in bytes, or None when unknown."""
    try:
        if sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        elif sys.platform.startswith("linux"):
            with open("/proc/meminfo", "r", encoding="ascii") as handle:
                for line in handle:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        elif sys.platform == "darwin":
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages * page_size)
        else:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages * page_size)
    except Exception:
        pass
    return None


def memory_budget(limit=None, *, fraction=0.6):
    """Resolve an explicit limit, TBCI_MEMORY_LIMIT, or a fraction of RAM."""
    if limit is None:
        limit = os.environ.get("TBCI_MEMORY_LIMIT")
    if limit is not None and str(limit).strip():
        return parse_bytes(limit)
    available = available_memory_bytes()
    if available is None:
        return None
    return max(1, int(available * float(fraction)))


def resolve_workers(n_jobs, n_tasks, *, bytes_per_task=0, memory_fraction=0.6,
                    memory_limit=None):
    """Choose worker count bounded by task count, CPUs, and memory."""
    tasks = max(1, int(n_tasks))
    if n_jobs is None:
        workers = os.cpu_count() or 1
    else:
        try:
            requested = float(n_jobs)
            workers = (
                (os.cpu_count() or 1)
                if (not math.isfinite(requested) or requested <= 0)
                else int(requested)
            )
        except (TypeError, ValueError):
            workers = 1
    workers = max(1, min(int(workers), tasks))
    if bytes_per_task and bytes_per_task > 0:
        budget = memory_budget(memory_limit, fraction=memory_fraction)
        if budget:
            by_memory = max(1, int(budget // int(bytes_per_task)))
            workers = min(workers, by_memory)
    return max(1, int(workers))


def estimate_documents_memory(texts, *, sample=64):
    """Estimate peak tokenization memory from a sample of document strings.

    The full path materializes raw strings, Python token objects and Rust token
    copies, so the estimate is deliberately conservative. It is used to choose
    streaming before those allocations happen, never to promise an exact cap.
    """
    n = len(texts)
    if n == 0:
        return {"raw_bytes": 0, "tokens": 0, "peak_bytes": 0}
    step = max(1, n // max(1, int(sample)))
    sampled = 0
    raw_chars = 0
    token_count = 0
    token_chars = 0
    for i in range(0, n, step):
        text = texts[i]
        if not isinstance(text, str):
            text = ""
        sampled += 1
        encoded = text.encode("utf-8", "ignore")
        raw_chars += len(encoded)
        tokens = text.split()
        # Whitespace tokenization misses CJK text, where a tokenizer produces
        # roughly one token per one to two characters. Keep the estimate
        # conservative so streaming triggers before an out-of-memory failure.
        non_ascii = sum(1 for ch in text if ord(ch) > 127)
        token_count += max(len(tokens), (non_ascii + 1) // 2)
        if tokens:
            token_chars += sum(len(t) for t in tokens)
    if sampled == 0:
        return {"raw_bytes": 0, "tokens": 0, "peak_bytes": 0}
    scale = float(n) / float(sampled)
    raw_bytes = int(raw_chars * scale)
    tokens = int(token_count * scale)
    avg_token_chars = (token_chars / max(1, token_count))
    # Python string objects, token lists, and the temporary Rust token vectors.
    peak = (
        n * 64
        + raw_bytes * 2
        + tokens * (80 + int(avg_token_chars))
    )
    return {"raw_bytes": raw_bytes, "tokens": tokens, "peak_bytes": int(peak)}


_BLAS_BACKEND_CACHE = {"checked": False, "backend": None}


def _blas_candidate_paths():
    import glob
    import numpy

    package_dir = os.path.dirname(os.path.abspath(numpy.__file__))
    site_dir = os.path.dirname(package_dir)
    candidates = []
    for folder in (
        os.path.join(site_dir, "numpy.libs"),
        os.path.join(package_dir, ".libs"),
        os.path.join(package_dir, ".dylibs"),
    ):
        if not os.path.isdir(folder):
            continue
        for path in sorted(glob.glob(os.path.join(folder, "*"))):
            lower = os.path.basename(path).lower()
            if "openblas" in lower or "mkl" in lower:
                candidates.append(path)
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    path = line.strip().split()[-1] if line.strip() else ""
                    lower = os.path.basename(path).lower()
                    if path.startswith("/") and (
                        "openblas" in lower or "mkl_rt" in lower
                    ):
                        if path not in candidates:
                            candidates.append(path)
        except OSError:
            pass
    return candidates


def _blas_symbol_pairs():
    return (
        (
            "scipy_openblas_get_num_threads64_",
            "scipy_openblas_set_num_threads64_",
        ),
        (
            "scipy_openblas_get_num_threads",
            "scipy_openblas_set_num_threads",
        ),
        (
            "openblas_get_num_threads64_",
            "openblas_set_num_threads64_",
        ),
        ("openblas_get_num_threads", "openblas_set_num_threads"),
        ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads"),
    )


def _probe_blas_backend():
    if _BLAS_BACKEND_CACHE["checked"]:
        return _BLAS_BACKEND_CACHE["backend"]
    handles = []
    try:
        handles.append(ctypes.CDLL(None))
    except Exception:
        pass
    for path in _blas_candidate_paths():
        try:
            handles.append(ctypes.CDLL(path))
        except Exception:
            continue
    backend = None
    for handle in handles:
        for getter_name, setter_name in _blas_symbol_pairs():
            try:
                getter = getattr(handle, getter_name)
                setter = getattr(handle, setter_name)
            except AttributeError:
                continue
            getter.restype = ctypes.c_int
            getter.argtypes = []
            setter.restype = None
            setter.argtypes = [ctypes.c_int]
            backend = (getter, setter, getter_name.rsplit("_get", 1)[0])
            break
        if backend is not None:
            break
    _BLAS_BACKEND_CACHE["checked"] = True
    _BLAS_BACKEND_CACHE["backend"] = backend
    return backend


def blas_threads_per_worker(workers):
    """Partition CPU cores across worker threads without oversubscribing."""
    cpus = os.cpu_count() or 1
    return max(1, int(cpus) // max(1, int(workers)))


def blas_thread_count():
    """Return the active NumPy BLAS thread count, or None when undetectable."""
    backend = _probe_blas_backend()
    if backend is not None:
        try:
            return int(backend[0]())
        except Exception:
            pass
    try:
        import threadpoolctl

        info = threadpoolctl.threadpool_info()
        if info:
            values = [
                int(item["num_threads"])
                for item in info
                if "num_threads" in item
            ]
            if values:
                return max(values)
    except Exception:
        pass
    return None


def describe_runtime():
    import numpy

    backend = _probe_blas_backend()
    try:
        import threadpoolctl

        has_threadpoolctl = bool(threadpoolctl.threadpool_info())
    except Exception:
        has_threadpoolctl = False
    return {
        "cpu_count": os.cpu_count() or 1,
        "available_memory_bytes": available_memory_bytes(),
        "memory_limit_bytes": memory_budget(),
        "numpy_version": numpy.__version__,
        "blas_thread_control": bool(backend is not None or has_threadpoolctl),
        "blas_backend": backend[2] if backend is not None else None,
        "blas_threads_current": blas_thread_count(),
    }


@contextlib.contextmanager
def blas_threads(n_threads):
    """Limit NumPy BLAS threads for a block.

    Applies the loaded NumPy OpenBLAS or MKL setter directly before entering
    threadpoolctl. NumPy 2.6 renamed its bundled OpenBLAS library to a name
    older threadpoolctl releases do not recognize, so relying on threadpoolctl
    alone can leave NumPy at its original thread count while only limiting
    SciPy or scikit-learn pools. Applying both keeps NumPy controlled across
    versions and still covers other loaded pools. Yields True when a controller
    was active and False when no runtime knob could be found. NumPy does not
    expose a per-operation thread argument, so apply this around large matrix
    blocks.
    """
    count = max(1, int(n_threads))
    backend = _probe_blas_backend()
    previous = None
    if backend is not None:
        try:
            previous = int(backend[0]())
            backend[1](count)
        except Exception:
            previous = None
    try:
        try:
            import threadpoolctl

            info = threadpoolctl.threadpool_info()
        except Exception:
            info = []
        if info:
            with threadpoolctl.threadpool_limits(limits=count):
                yield True
            return
        yield previous is not None
    finally:
        if backend is not None and previous is not None:
            try:
                backend[1](previous)
            except Exception:
                pass


__all__ = [
    "parse_bytes",
    "available_memory_bytes",
    "memory_budget",
    "resolve_workers",
    "estimate_documents_memory",
    "describe_runtime",
    "blas_threads",
    "blas_threads_per_worker",
    "blas_thread_count",
]