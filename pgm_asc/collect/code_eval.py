"""Linux subprocess judging for short, untrusted Python benchmark solutions."""
from __future__ import annotations

import contextlib
import ctypes as c
import io
import json
import resource
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

_PASS = b"PGM_TESTS_PASSED\n"
_SANDBOX_ERROR = 125


class _LandlockPath(c.Structure):
    _pack_ = 1
    _fields_ = [("access", c.c_uint64), ("fd", c.c_int32)]


def _isolate():
    import errno
    import os

    libc = c.CDLL(None, use_errno=True)
    seccomp = c.CDLL("libseccomp.so.2", use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.syscall(444, 0, 0, 1) < 3:
        raise OSError("Landlock ABI 3 and no_new_privs are required")

    # Landlock ABI 3 filesystem rights include writes, rename, creation and truncate.
    access = c.c_uint64((1 << 15) - 1)
    rules = libc.syscall(444, c.byref(access), c.sizeof(access), 0)
    if rules < 0:
        raise OSError("Cannot create Landlock ruleset")
    try:
        fd = os.open(sysconfig.get_path("stdlib"), os.O_PATH | os.O_CLOEXEC)
        try:
            rule = _LandlockPath((1 << 2) | (1 << 3), fd)  # read files and directories
            if libc.syscall(445, rules, 1, c.byref(rule), 0) != 0:
                raise OSError("Cannot grant read-only standard library access")
        finally:
            os.close(fd)
        if libc.syscall(446, rules, 0) != 0:
            raise OSError("Cannot apply Landlock restrictions")
    finally:
        os.close(rules)

    seccomp.seccomp_init.argtypes = [c.c_uint32]
    seccomp.seccomp_init.restype = c.c_void_p
    seccomp.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
    seccomp.seccomp_load.argtypes = [c.c_void_p]
    seccomp.seccomp_release.argtypes = [c.c_void_p]
    context = seccomp.seccomp_init(0x00050000 | errno.EPERM)
    if not context:
        raise OSError("Cannot allocate seccomp ruleset")
    try:
        # CPython can read its stdlib and use memory. Process creation, networking,
        # IPC, signals to other processes, exec and other syscalls remain denied.
        allowed = (
            "read", "readv", "pread64", "write", "writev", "close", "lseek", "openat", "newfstatat",
            "fstat", "statx", "access", "faccessat2", "getdents64", "readlink", "readlinkat", "getcwd",
            "mmap", "mprotect", "munmap", "mremap", "brk", "madvise", "futex", "rt_sigaction", "rt_sigprocmask",
            "rt_sigreturn", "sigaltstack", "getrandom", "clock_gettime", "clock_getres", "gettimeofday", "getpid",
            "gettid", "getuid", "geteuid", "getgid", "getegid", "sched_yield", "exit", "exit_group",
        )
        for name in allowed:
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or seccomp.seccomp_rule_add(context, 0x7fff0000, number, 0) != 0:
                raise OSError(f"Cannot allow {name} in the Python sandbox")
        if seccomp.seccomp_load(context) != 0:
            raise OSError("Cannot load seccomp restrictions")
    finally:
        seccomp.seccomp_release(context)


def _worker():
    payload = json.load(sys.stdin)
    # Load commonly used standard library modules before access restrictions so
    # their dynamically linked runtime libraries are already mapped.
    import collections
    import datetime
    import decimal
    import fractions
    import hashlib
    import math
    import random
    import statistics

    random.seed(0)
    try:
        for key, limit in ((resource.RLIMIT_CPU, 6), (resource.RLIMIT_AS, 256 << 20),
                           (resource.RLIMIT_FSIZE, 4096), (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 16)):
            resource.setrlimit(key, (limit, limit))
        _isolate()
    except OSError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(_SANDBOX_ERROR)

    namespace = {"__name__": "__candidate__"}
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(payload["imports"], "<test imports>", "exec"), namespace)
            exec(compile(payload["source"], "<candidate>", "exec"), namespace)
            exec(compile(payload["tests"], "<tests>", "exec"), namespace)
    except BaseException:
        raise SystemExit(1)
    sys.stdout.buffer.write(_PASS)


def passes_tests(source, imports, assertions):
    """Require all supplied assertions to pass in a fresh restricted interpreter."""
    payload = json.dumps({"source": source, "imports": "\n".join(imports), "tests": "\n".join(assertions)}).encode()
    with tempfile.TemporaryFile(dir="/tmp") as output, tempfile.TemporaryFile(dir="/tmp") as errors:
        try:
            result = subprocess.run(
                ["/usr/bin/python3", "-s", "-S", str(Path(__file__).resolve())], input=payload, stdout=output,
                stderr=errors, timeout=10, cwd="/tmp", env={"LC_ALL": "C.UTF-8", "PYTHONHASHSEED": "0"}, check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        if result.returncode == _SANDBOX_ERROR:
            errors.seek(0)
            raise RuntimeError(f"Python sandbox could not start: {errors.read(4096).decode(errors='replace').strip()}")
        output.seek(0)
        return result.returncode == 0 and output.read(len(_PASS) + 1) == _PASS


if __name__ == "__main__":
    _worker()
