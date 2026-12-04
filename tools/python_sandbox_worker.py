"""Child process for the ``run_python`` tool (started by tools/python_sandbox.py).

Started fresh for every run with ``python -I`` (no environment-variable config,
no user site, the script's folder not on sys.path), a clean environment without
API keys, an empty temporary working directory, and, on Windows, inside a Job
Object that caps memory, CPU time, and child processes.

1. Reads one JSON request from stdin: the code, the modules to preload, and the
   output limit.
2. Imports the requested allowed libraries (numpy, sympy, ...) while the process
   is still unrestricted: they legitimately use ctypes, DLL loading, and similar
   during import.
3. Installs an audit hook (it cannot be removed) that blocks file writes, reading
   files outside the Python installation, network access, starting processes,
   ctypes, and similar, then runs the code with stdout/stderr captured (capped).
4. Writes one result line, prefixed with a sentinel, to the real stdout.

The audit hook is defense in depth on top of the static checks in
python_sandbox.py and the OS-level limits; it is not a complete sandbox by itself.
"""

import ast
import io
import json
import linecache
import os
import sys
import traceback

SENTINEL = "\x1e__SANDBOX_RESULT__"
CODE_NAME = "<code>"

# Blocked after the preload phase. Prefixes match whole event families.
BLOCKED_PREFIXES = (
    "ctypes.", "socket.", "_winapi.", "winreg.", "msvcrt.", "_wmi.", "subprocess.",
    "_posixsubprocess.", "shutil.", "tempfile.", "urllib.", "http.", "ftplib.",
    "smtplib.", "poplib.", "imaplib.", "nntplib.", "telnetlib.", "webbrowser.",
    "sqlite3.", "mmap.", "pty.", "fcntl.", "resource.", "signal.", "os.exec",
    "os.spawn", "os.posix_spawn", "os.fork", "sys.remote_exec", "cpython.remote_debugger",
)
BLOCKED_EVENTS = frozenset({
    "os.system", "os.startfile", "os.kill", "os.killpg", "os.putenv", "os.unsetenv",
    "os.add_dll_directory", "os.chdir", "os.chmod", "os.chown", "os.chflags",
    "os.lchflags", "os.lchmod", "os.link", "os.symlink", "os.rename", "os.replace",
    "os.remove", "os.rmdir", "os.mkdir", "os.truncate", "os.utime", "os.listxattr",
    "os.getxattr", "os.setxattr", "os.removexattr", "os.listdrives", "os.listmounts",
    "os.listvolumes", "builtins.input", "builtins.input/result",
})
PATH_EVENTS = frozenset({"os.listdir", "os.scandir", "glob.glob", "glob.glob/2", "os.walk", "os.fwalk"})
# Modules that may not be loaded (for the first time) once the code runs.
RISKY_IMPORTS = frozenset({
    "ctypes", "_ctypes", "socket", "_socket", "ssl", "_ssl", "subprocess", "_winapi",
    "_posixsubprocess", "multiprocessing", "_multiprocessing", "winreg", "_winreg",
    "msvcrt", "_overlapped", "asyncio", "http", "urllib", "ftplib", "smtplib", "poplib",
    "imaplib", "sqlite3", "_sqlite3", "webbrowser", "mmap", "pty", "fcntl", "_wmi",
    "shutil", "tempfile",
})
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC | getattr(os, "O_EXCL", 0)


class SandboxViolation(PermissionError):
    pass


class CappedWriter(io.TextIOBase):
    """Collects printed text up to a limit; the rest is dropped."""

    def __init__(self, limit: int):
        self.limit = limit
        self.parts = []
        self.size = 0
        self.truncated = False

    def write(self, text):
        if not isinstance(text, str):
            text = str(text)
        room = self.limit - self.size
        if room > 0:
            piece = text[:room]
            self.parts.append(piece)
            self.size += len(piece)
        if len(text) > max(room, 0):
            self.truncated = True
        return len(text)

    def writable(self):
        return True

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"

    def text(self):
        return "".join(self.parts)


def _norm(path):
    return os.path.normcase(os.path.abspath(path))


def make_hook(roots):
    def inside_roots(path):
        try:
            candidate = _norm(os.fsdecode(path))
        except (TypeError, ValueError):
            return False
        return any(candidate == root or candidate.startswith(root + os.sep) for root in roots)

    def block(event):
        raise SandboxViolation(f"Blocked by the sandbox: {event}")

    def hook(event, args):
        if event == "open":
            path = args[0] if args else None
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else None
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & WRITE_FLAGS
            )
            if isinstance(path, int):  # an already-open descriptor
                if writing and path not in (1, 2):
                    block("writing to a file")
                return
            if writing:
                block(f"writing a file ({path!r})")
            if not inside_roots(path):
                block(f"reading a file outside the Python installation ({path!r})")
            return
        if event in PATH_EVENTS:
            path = args[0] if args and args[0] is not None else "."
            if isinstance(path, int) or not inside_roots(path):
                block(f"listing a folder ({path!r})")
            return
        if event == "import":
            if args and str(args[0]).split(".")[0] in RISKY_IMPORTS:
                block(f"importing {args[0]}")
            return
        if event in BLOCKED_EVENTS or event.startswith(BLOCKED_PREFIXES):
            block(event)

    return hook


def format_error(exc):
    if isinstance(exc, MemoryError):
        return "MemoryError: the code exceeded the sandbox memory limit."
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == CODE_NAME]
    lines = []
    if frames:
        lines.append("Traceback (most recent call last):")
        lines.extend(f"  line {f.lineno}: {(f.line or '').strip()}" for f in frames)
    lines.extend(line.rstrip("\n") for line in traceback.format_exception_only(type(exc), exc))
    return "\n".join(lines)


def main():
    request = json.loads(sys.stdin.read())
    code = request["code"]
    output = CappedWriter(int(request.get("max_output", 8000)))
    real_stdout = sys.stdout

    # Phase 1 (unrestricted): load the allowed libraries the code imports.
    for name in request.get("preload", []):
        try:
            __import__(name)
        except Exception:
            pass  # the code's own import statement reports the error
    for name in request.get("preload_optional", []):
        try:
            __import__(name)
        except Exception:
            pass

    roots = tuple(sorted({_norm(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix) if p}))
    linecache.cache[CODE_NAME] = (len(code), None, code.splitlines(True), CODE_NAME)
    sys.stdin = io.StringIO("")
    sys.addaudithook(make_hook(roots))

    # Phase 2 (restricted): run the code, REPL-style for a final bare expression.
    result = {"ok": True, "error": None}
    sys.stdout = sys.stderr = output
    try:
        tree = ast.parse(code, CODE_NAME, "exec")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        namespace = {"__name__": "__main__"}
        exec(compile(tree, CODE_NAME, "exec"), namespace)
        if last is not None:
            value = eval(compile(last, CODE_NAME, "eval"), namespace)
            if value is not None:
                print(repr(value))
    except SystemExit:
        pass
    except BaseException as exc:  # includes MemoryError, KeyboardInterrupt
        result = {"ok": False, "error": format_error(exc)}
    finally:
        sys.stdout = real_stdout
        sys.stderr = sys.__stderr__
    result["stdout"] = output.text()
    result["truncated"] = output.truncated
    real_stdout.write(SENTINEL + json.dumps(result, ensure_ascii=False) + "\n")
    real_stdout.flush()


if __name__ == "__main__":
    main()
