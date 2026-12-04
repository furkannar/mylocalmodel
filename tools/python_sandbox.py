"""Run short Python verification scripts for the cloud models' ``run_python`` tool.

The tool is for light checks (a number, an identity, an eigenvalue, a quick
numerical integral), not pipelines. Every run gets a fresh child process
(tools/python_sandbox_worker.py) with layered limits:

1. Static checks here: code length, imports only from a small allowlist of light
   libraries, and no ``open``/``exec``/``eval``/``__import__``/dunder-attribute
   access (the usual ways out of a restricted namespace).
2. The worker's audit hook: no file writes, no reading outside the Python
   installation (so .env and your files are out of reach), no network, no
   processes, no ctypes.
3. The operating system: on Windows a Job Object caps memory and CPU time, allows
   no child processes, and kills the process when the run ends; on Linux/macOS,
   resource limits do the same job. A wall-clock timeout and an output cap apply
   everywhere.
4. A clean environment (no API keys) and an empty temporary working directory
   that is deleted afterwards.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

WORKER = Path(__file__).resolve().with_name("python_sandbox_worker.py")
SENTINEL = "\x1e__SANDBOX_RESULT__"

# Light libraries only: no pandas, torch, plotting, files, or network.
ALLOWED_IMPORTS = frozenset({
    "math", "cmath", "fractions", "decimal", "statistics", "itertools", "functools",
    "operator", "collections", "random", "re", "string", "json", "numbers", "heapq",
    "bisect", "typing", "dataclasses", "enum", "datetime", "textwrap",
    "numpy", "sympy", "scipy", "mpmath",
})
# scipy loads submodules lazily on attribute access; preload the common ones.
SCIPY_COMMON = ("scipy.integrate", "scipy.special", "scipy.optimize", "scipy.linalg", "scipy.constants")
BLOCKED_NAMES = frozenset({
    "__import__", "open", "exec", "eval", "compile", "input", "breakpoint", "help",
    "exit", "quit", "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "memoryview", "__builtins__", "__loader__", "__spec__",
})
# Dunder attributes allowed on objects; the rest (__class__, __subclasses__,
# __globals__, __dict__, ...) are blocked.
ALLOWED_DUNDERS = frozenset({
    "__init__", "__name__", "__doc__", "__len__", "__iter__", "__next__", "__repr__",
    "__str__", "__eq__", "__hash__", "__call__", "__getitem__", "__setitem__",
    "__contains__", "__add__", "__sub__", "__mul__", "__truediv__", "__neg__",
    "__abs__", "__float__", "__int__",
})


@dataclass
class SandboxLimits:
    cpu_seconds: float = 10.0
    wall_seconds: float = 20.0
    memory_mb: int = 512
    max_output_chars: int = 8_000
    max_code_chars: int = 6_000


class CodeRejected(ValueError):
    """The code was refused before running (static checks)."""


def check_code(code: str, limits: SandboxLimits, enforce: bool = True) -> Tuple[List[str], List[str]]:
    """Validate the code statically. Returns (modules to preload, optional preloads).

    With ``enforce=False`` (tests only) nothing is rejected, but the imports are
    still collected so the runtime guards can be tested on their own.
    """
    if not isinstance(code, str) or not code.strip():
        raise CodeRejected("'code' must be a non-empty string.")
    if len(code) > limits.max_code_chars:
        raise CodeRejected(f"The code is longer than {limits.max_code_chars} characters; keep checks short.")
    try:
        tree = ast.parse(code, "<code>", "exec")
    except SyntaxError as exc:
        raise CodeRejected(f"SyntaxError: {exc.msg} (line {exc.lineno})") from exc

    preload: List[str] = []
    optional: List[str] = []
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if enforce and root not in ALLOWED_IMPORTS:
                    raise CodeRejected(_import_message(alias.name))
                preload.append(alias.name)
                aliases[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                raise CodeRejected("Relative imports are not allowed.")
            root = node.module.split(".")[0]
            if enforce and root not in ALLOWED_IMPORTS:
                raise CodeRejected(_import_message(node.module))
            preload.append(node.module)
            optional.extend(f"{node.module}.{alias.name}" for alias in node.names if alias.name != "*")
        elif enforce and isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise CodeRejected(f"'{node.id}' is not available in the sandbox.")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if enforce and attr.startswith("__") and attr.endswith("__") and attr not in ALLOWED_DUNDERS:
                raise CodeRejected(f"Access to '{attr}' is not allowed in the sandbox.")
    # Submodules used through an alias, e.g. `import scipy as sp; sp.integrate.quad(...)`.
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
            optional.append(f"{aliases[node.value.id]}.{node.attr}")
    if any(name.split(".")[0] == "scipy" for name in preload):
        optional.extend(SCIPY_COMMON)
    return sorted(set(preload)), sorted(set(optional) - set(preload))


def _import_message(name: str) -> str:
    allowed = ", ".join(sorted(ALLOWED_IMPORTS))
    return f"Importing '{name}' is not allowed. Allowed modules: {allowed}."


# ----------------------------------------------------------------------
# OS-level limits
# ----------------------------------------------------------------------

class _WindowsJob:
    """A Job Object that caps memory and CPU time and forbids child processes."""

    def __init__(self, limits: SandboxLimits):
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32 = kernel32

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC_LIMIT(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class EXTENDED_LIMIT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BASIC_LIMIT),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        class BASIC_ACCOUNTING(ctypes.Structure):
            _fields_ = [
                ("TotalUserTime", ctypes.c_longlong),
                ("TotalKernelTime", ctypes.c_longlong),
                ("ThisPeriodTotalUserTime", ctypes.c_longlong),
                ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
                ("TotalPageFaultCount", wintypes.DWORD),
                ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD),
                ("TotalTerminatedProcesses", wintypes.DWORD),
            ]

        self._EXTENDED_LIMIT = EXTENDED_LIMIT
        self._BASIC_ACCOUNTING = BASIC_ACCOUNTING
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        self.handle = kernel32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObject failed")
        info = EXTENDED_LIMIT()
        info.BasicLimitInformation.LimitFlags = (
            0x0002    # JOB_OBJECT_LIMIT_PROCESS_TIME
            | 0x0008  # JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | 0x0100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | 0x0400  # JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
            | 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        info.BasicLimitInformation.PerProcessUserTimeLimit = int(limits.cpu_seconds * 10_000_000)  # 100 ns units
        info.BasicLimitInformation.ActiveProcessLimit = 1  # no child processes
        info.ProcessMemoryLimit = limits.memory_mb * 1024 * 1024
        if not kernel32.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.get_last_error()
            self.close()
            raise OSError(error, "SetInformationJobObject failed")

    def assign(self, process: subprocess.Popen) -> None:
        if not self._kernel32.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise OSError(self._ctypes.get_last_error(), "AssignProcessToJobObject failed")

    def stats(self) -> Tuple[Optional[float], Optional[float]]:
        """(CPU seconds used, peak memory in MB)."""
        ctypes = self._ctypes
        accounting = self._BASIC_ACCOUNTING()
        extended = self._EXTENDED_LIMIT()
        cpu = peak = None
        if self._kernel32.QueryInformationJobObject(self.handle, 1, ctypes.byref(accounting), ctypes.sizeof(accounting), None):
            cpu = (accounting.TotalUserTime + accounting.TotalKernelTime) / 10_000_000
        if self._kernel32.QueryInformationJobObject(self.handle, 9, ctypes.byref(extended), ctypes.sizeof(extended), None):
            peak = extended.PeakProcessMemoryUsed / (1024 * 1024)
        return cpu, peak

    def terminate(self) -> None:
        if self.handle:
            self._kernel32.TerminateJobObject(self.handle, 1)

    def close(self) -> None:
        if self.handle:
            self._kernel32.CloseHandle(self.handle)  # KILL_ON_JOB_CLOSE ends anything left
            self.handle = None


def _posix_limits(limits: SandboxLimits):
    def apply():
        import resource
        cpu = int(limits.cpu_seconds) + 1
        memory = limits.memory_mb * 1024 * 1024 * 2  # address space is larger than resident memory
        for name, value in (("RLIMIT_CPU", (cpu, cpu)), ("RLIMIT_AS", (memory, memory)),
                            ("RLIMIT_FSIZE", (0, 0)), ("RLIMIT_NPROC", (0, 0)), ("RLIMIT_CORE", (0, 0))):
            try:
                resource.setrlimit(getattr(resource, name), value)
            except (AttributeError, ValueError, OSError):
                pass
    return apply


def _clean_env() -> dict:
    """Only what Python needs to start; no API keys or other secrets."""
    env = {
        "PATH": os.path.dirname(sys.executable),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    if os.name == "nt":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return env


# ----------------------------------------------------------------------
# Running code
# ----------------------------------------------------------------------

def run_python(code: str, limits: Optional[SandboxLimits] = None, *, skip_static_checks: bool = False) -> dict:
    """Run one script. Returns a dict with ok, stdout, truncated, error, limit_hit,
    elapsed_ms, cpu_seconds, and peak_memory_mb. Never raises for bad code.

    ``skip_static_checks`` exists only so tests can exercise the runtime guards.
    """
    limits = limits or SandboxLimits()
    started = time.perf_counter()
    result = {"ok": False, "stdout": "", "truncated": False, "error": None, "limit_hit": None,
              "elapsed_ms": 0, "cpu_seconds": None, "peak_memory_mb": None}
    try:
        preload, optional = check_code(code, limits, enforce=not skip_static_checks)
    except CodeRejected as exc:
        result["error"] = f"Rejected before running: {exc}"
        return result

    workdir = tempfile.mkdtemp(prefix="pysandbox_")
    job = None
    process = None
    try:
        popen_args = dict(
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd=workdir, env=_clean_env(),
        )
        if os.name == "nt":
            job = _WindowsJob(limits)
            popen_args["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        else:
            popen_args["preexec_fn"] = _posix_limits(limits)
        process = subprocess.Popen([sys.executable, "-I", "-X", "utf8", str(WORKER)], **popen_args)
        if job is not None:
            job.assign(process)  # before the code is sent, so it never runs unconfined

        # Read output on a thread, keeping at most `cap` bytes; flooding stops the run.
        cap = limits.max_output_chars * 4 + 65_536
        chunks: List[bytes] = []
        overflow = threading.Event()

        def reader():
            size = 0
            while True:
                chunk = process.stdout.read1(65_536)
                if not chunk:
                    break
                if size < cap:
                    chunks.append(chunk[: cap - size])
                size += len(chunk)
                if size > cap and not overflow.is_set():
                    overflow.set()
                    _kill(process, job)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        request = {"code": code, "preload": preload, "preload_optional": optional,
                   "max_output": limits.max_output_chars}
        try:
            process.stdin.write(json.dumps(request).encode("utf-8"))
            process.stdin.close()
        except OSError:
            pass  # the process already ended; reported below
        timed_out = False
        try:
            process.wait(timeout=limits.wall_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill(process, job)
            process.wait(timeout=5)
        thread.join(timeout=5)

        if job is not None:
            result["cpu_seconds"], result["peak_memory_mb"] = job.stats()
            if result["cpu_seconds"] is not None:
                result["cpu_seconds"] = round(result["cpu_seconds"], 2)
            if result["peak_memory_mb"] is not None:
                result["peak_memory_mb"] = round(result["peak_memory_mb"], 1)
        text = b"".join(chunks).decode("utf-8", errors="replace")
        before, sep, after = text.partition(SENTINEL)
        envelope = None
        if sep:
            try:
                envelope = json.loads(after.strip().splitlines()[0])
            except (ValueError, IndexError):
                envelope = None
        if envelope is not None:
            result.update(ok=bool(envelope.get("ok")), error=envelope.get("error"),
                          stdout=(before + (envelope.get("stdout") or ""))[: limits.max_output_chars],
                          truncated=bool(envelope.get("truncated")))
            if result["error"] and result["error"].startswith("MemoryError"):
                result["limit_hit"] = "memory"
        else:
            result["stdout"] = before[: limits.max_output_chars]
            cpu = result["cpu_seconds"] or 0
            if overflow.is_set():
                result["limit_hit"], message = "output", "the code printed too much output and was stopped."
            elif timed_out:
                result["limit_hit"], message = "time", f"the code ran longer than {limits.wall_seconds:g} s and was stopped."
            elif cpu >= limits.cpu_seconds * 0.9:
                result["limit_hit"], message = "cpu", f"the code used more than {limits.cpu_seconds:g} s of CPU time and was stopped."
            elif (result["peak_memory_mb"] or 0) >= limits.memory_mb * 0.9:
                result["limit_hit"], message = "memory", f"the code exceeded the {limits.memory_mb} MB memory limit."
            else:
                message = f"the process ended unexpectedly (exit code {process.returncode})."
            result["error"] = f"Sandbox limit: {message}"
    except Exception as exc:  # failure to start the sandbox itself
        result["error"] = f"The sandbox could not run the code: {exc}"
        if process is not None and process.poll() is None:
            _kill(process, job)
    finally:
        if job is not None:
            job.close()
        shutil.rmtree(workdir, ignore_errors=True)
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return result


def _kill(process: subprocess.Popen, job) -> None:
    try:
        if job is not None:
            job.terminate()
        process.kill()
    except OSError:
        pass
