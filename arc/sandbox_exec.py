"""Start bubblewrap with a seccomp filter that forbids new user namespaces (arc/sandbox.py).

bubblewrap 0.8 has --disable-userns; the bubblewrap here (0.6.1) does not, and nothing is installed on this machine.
Without it a sandboxed process can run `unshare -Urm`, make its own user and mount namespace, and bind any
read-only folder over a path such as runs/<id>/keys/ for whatever it starts in there. This launcher compiles a
seccomp program that refuses that, hands it to bwrap through --seccomp FD, and executes bwrap:

    python -I arc/sandbox_exec.py <bwrap arguments...>

The filter (x86_64 and aarch64; any other architecture is refused, so nothing runs unfiltered):
  unshare, clone   with CLONE_NEWUSER in the flags     EPERM
  clone3           (its flags sit in memory a filter can't read)   ENOSYS, so libc falls back to clone
  x32 system calls (x86_64)                            EPERM
  everything else                                      allowed
bwrap applies it after building the sandbox, so bwrap itself is not limited; the sandboxed program and all it starts
are, for good (a seccomp filter can't be removed, and no_new_privs keeps it across exec).
"""
from __future__ import annotations

import os
import platform
import shutil
import struct
import sys

CLONE_NEWUSER = 0x10000000
RET_ALLOW = 0x7FFF0000
RET_ERRNO = 0x00050000
EPERM, ENOSYS = 1, 38
# architecture: (AUDIT_ARCH, unshare, clone, clone3)
ARCH = {"x86_64": (0xC000003E, 272, 56, 435), "aarch64": (0xC00000B7, 97, 220, 435)}


def program(machine: str | None = None) -> bytes:
    """The filter as struct sock_filter[] (u16 code, u8 jt, u8 jf, u32 k), native byte order."""
    m = machine or platform.machine()
    if m not in ARCH:
        raise SystemExit(f"sandbox_exec: no seccomp filter for {m}: refusing to start a sandbox without one")
    audit, unshare, clone, clone3 = ARCH[m]
    ld, jeq, jge, jset, ret = 0x20, 0x15, 0x35, 0x45, 0x06
    insns = [
        (ld, 0, 0, 4),                       # 0  A = arch
        (jeq, 0, 10, audit),                 # 1  other architecture -> 12 (EPERM)
        (ld, 0, 0, 0),                       # 2  A = syscall number
        (jge, 8, 0, 0x40000000),             # 3  x32 -> 12 (EPERM)
        (jeq, 3, 0, unshare),                # 4  -> 8
        (jeq, 2, 0, clone),                  # 5  -> 8
        (jeq, 4, 0, clone3),                 # 6  -> 11 (ENOSYS)
        (ret, 0, 0, RET_ALLOW),              # 7
        (ld, 0, 0, 16),                      # 8  A = low 32 bits of the first argument (the flags)
        (jset, 2, 0, CLONE_NEWUSER),         # 9  CLONE_NEWUSER -> 12 (EPERM)
        (ret, 0, 0, RET_ALLOW),              # 10
        (ret, 0, 0, RET_ERRNO | ENOSYS),     # 11
        (ret, 0, 0, RET_ERRNO | EPERM),      # 12
    ]
    return b"".join(struct.pack("=HBBI", *i) for i in insns)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    r, w = os.pipe()  # the program is a few hundred bytes: it fits the pipe, and bwrap reads it to the end
    os.write(w, program())
    os.close(w)
    os.set_inheritable(r, True)
    bwrap = shutil.which("bwrap") or "/usr/bin/bwrap"
    os.execv(bwrap, [bwrap, "--seccomp", str(r), *args])


if __name__ == "__main__":
    main()
