#!/usr/bin/env python3
"""Become a command that cannot keep data in the kernel.

    python3 launch.py <command> [<argument> ...]

measure.sh starts the build, compress and decompress through this file. It installs a filter on
its own process and then becomes the command, so the filter holds for the command and for
everything the command starts, under whatever account it switches to.

Some system calls leave data in the kernel that outlives the program that made it: System V
shared memory, semaphores and message queues, POSIX message queues, and kernel keys. None of it
is a file, so removing what compress owns does not remove it, and decompress could pick it up.
The filter refuses those calls with "Operation not permitted". A codec has no use for them.

The filter refuses fallocate as well, which takes room on the disk without writing it. Of the
ways to take room on the disk, it is the only one measured besides writing. With it refused,
filling the disk takes as long as writing it does, so that the grader can stop a program at the
disk limit before the disk is full.

Python ignores two signals for itself, and what is ignored stays ignored in the command a process
becomes. So they are given their default again first: a codec is started as a shell would start
it.
"""

from __future__ import annotations

import ctypes
import os
import signal
import struct
import sys

# The system calls that keep data in the kernel after the process that made it has ended, by
# their x86-64 numbers: System V shared memory, semaphores and message queues, POSIX message
# queues, and kernel keys. A grading container cannot make a namespace of its own for them, so
# a filter refuses them.
KERNEL_STORE_CALLS = (29, 30, 31, 64, 65, 66, 67, 68, 69, 70, 71, 220, 240, 241, 242, 243, 244, 245, 248, 249, 250)
# fallocate, by its x86-64 number: room on the disk without writing it.
ROOM_WITHOUT_WRITING_CALLS = (285,)
REFUSED_CALLS = KERNEL_STORE_CALLS + ROOM_WITHOUT_WRITING_CALLS


def deny_kernel_stores() -> None:
    """Refuse, for this process and everything it starts, the system calls in REFUSED_CALLS and
    every call made through another architecture's table (which would reach the same stores
    under other numbers)."""
    allow = 0x7FFF0000
    refuse = 0x00050000 | 1  # fail the call with EPERM
    x86_64 = 0xC000003E
    load_word, jump_if_equal, jump_if_at_least, give = 0x20, 0x15, 0x35, 0x06
    count = len(REFUSED_CALLS)

    def instruction(code: int, when_true: int, when_false: int, value: int) -> bytes:
        return struct.pack("HBBI", code, when_true, when_false, value)

    # Every jump lands on the last instruction, which refuses.
    program = [
        instruction(load_word, 0, 0, 4),
        instruction(jump_if_equal, 0, count + 3, x86_64),
        instruction(load_word, 0, 0, 0),
        instruction(jump_if_at_least, count + 1, 0, 0x40000000),
    ]
    for index, number in enumerate(REFUSED_CALLS):
        program.append(instruction(jump_if_equal, count - index, 0, number))
    program.append(instruction(give, 0, 0, allow))
    program.append(instruction(give, 0, 0, refuse))

    class FilterProgram(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("instructions", ctypes.c_void_p)]

    body = b"".join(program)
    buffer = ctypes.create_string_buffer(body, len(body))
    filter_program = FilterProgram(len(program), ctypes.addressof(buffer))
    libc = ctypes.CDLL(None, use_errno=True)
    set_no_new_privileges, set_seccomp, filter_mode = 38, 22, 2
    if libc.prctl(set_no_new_privileges, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not set no_new_privs")
    if libc.prctl(set_seccomp, filter_mode, ctypes.byref(filter_program), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not install the system call filter")


def default_signals() -> None:
    """Give the signals Python ignores (a write to a closed pipe, a file over its size limit)
    their default again."""
    for number in (signal.SIGPIPE, signal.SIGXFSZ):
        signal.signal(number, signal.SIG_DFL)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    deny_kernel_stores()
    default_signals()
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
