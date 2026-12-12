#!/usr/bin/env python3
"""Run a command while holding an exclusive lock on a file:  with_lock.py <lock file> <command> [args...]

POSIX (fcntl) lock: works across nodes on GPFS and is released when this process exits, even if it is killed.
Waits for the lock. Exits with the command's exit code. Standard library only.
"""
import fcntl
import os
import subprocess
import sys

lock_path, cmd = sys.argv[1], sys.argv[2:]
fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
fcntl.lockf(fd, fcntl.LOCK_EX)
sys.exit(subprocess.run(cmd).returncode)
