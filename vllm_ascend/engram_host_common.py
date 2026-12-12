# SPDX-License-Identifier: Apache-2.0
"""Host-only MemFabric transfers for immutable A2 Engram shards."""
import ctypes as c
import os
import socket
from pathlib import Path

ALIGN = 2 << 20


def align(size):
    return (size + ALIGN - 1) // ALIGN * ALIGN


def namespace():
    return [Path("/proc/sys/kernel/random/boot_id").read_text().strip(), os.stat("/proc/self/ns/pid").st_ino]


def address(endpoint):
    host, port = endpoint.rsplit(":", 1)
    socket.inet_pton(socket.AF_INET, host)
    if not 0 < int(port) <= 65535 or host == "0.0.0.0":
        raise ValueError("expected reachable IPv4:port")
    return host, int(port)


def open_engine(library, endpoint, port, timeout, base, size, ids=None, rows=None):
    lib = c.CDLL(library or "libengram_host_rdma.so")
    lib.mf_open.argtypes = [c.c_char_p, c.c_char_p, c.c_int, c.c_void_p, c.c_size_t, c.c_void_p, c.c_void_p]
    lib.mf_close.restype = None
    host = endpoint.split(":")[0]
    if port is None:
        with socket.socket() as probe:
            probe.bind((host, 0))
            port = probe.getsockname()[1]
    rc = lib.mf_open(endpoint.encode(), f"tcp://{host}:{port}".encode(), timeout, base, size, ids, rows)
    if rc:
        if rc != -1:
            lib.mf_close()
        raise RuntimeError(f"Host RDMA initialization failed ({rc}) at {endpoint}")
    return lib
