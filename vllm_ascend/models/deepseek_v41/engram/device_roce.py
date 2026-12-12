# SPDX-License-Identifier: Apache-2.0
"""Two-rank MemFabric Device RoCE sessions for independent A2 owners."""

import ctypes as c
import json
import subprocess
from functools import lru_cache
from ipaddress import IPv4Address
from pathlib import Path


@lru_cache(maxsize=32)
def _device_ip(physical):
    path = Path("/etc/hccn.conf")
    if path.is_file():
        for line in path.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == f"address_{physical}":
                return str(IPv4Address(value.strip()))
    result = subprocess.run(
        ["/usr/local/Ascend/driver/tools/hccn_tool", "-i", str(physical), "-ip", "-g"],
        check=True,
        timeout=10,
        capture_output=True,
        text=True,
    )
    for line in result.stdout.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "ipaddr":
            return str(IPv4Address(value.strip()))
    raise RuntimeError(f"No RoCE address for physical device {physical}")


def descriptor(physical, port):
    return dict(device_id=physical, device_ip=_device_ip(physical), device_port=port)


def rank_table(owner_host, owner, reader_host, reader):
    servers = {}
    peers = [(owner_host, owner), (reader_host, reader)]
    if owner_host == reader_host and owner["device_id"] == reader["device_id"]:
        raise ValueError("A2 RoCE requires distinct NICs")
    peers.sort(key=lambda pair: (pair[0], pair[1]["device_id"]))
    for rank, (host, peer) in enumerate(peers):
        device = dict(
            device_id=str(int(peer["device_id"])), device_ip=str(IPv4Address(peer["device_ip"])), rank_id=str(rank)
        )
        if peer["device_port"] is not None:
            if not 0 < peer["device_port"] < 65536:
                raise ValueError("invalid device port")
            device["device_port"] = str(peer["device_port"])
        servers.setdefault(str(IPv4Address(host)), []).append(device)
    table = dict(
        server_count=str(len(servers)),
        server_list=[dict(server_id=host, device=devices) for host, devices in servers.items()],
        version="1.0",
        status="completed",
    )
    return table, int(peers[0][1] is not owner)


class _HostTable(c.Structure):
    _fields_ = [("data", c.c_void_p), ("rows", c.c_size_t), ("width", c.c_size_t)]


class DeviceRoceEngine:
    def __init__(self, endpoint, device, library_path=None, *, listen_port=None, local_comm_res=None):
        self.device = device
        self.listen_port = listen_port
        self.lib = c.CDLL(library_path or "libmf_hybm_device_roce.so")
        p, s, i = c.c_void_p, c.c_size_t, c.c_int
        self.lib.hybm_roce_error.restype = c.c_char_p
        self.lib.hybm_roce_open.argtypes = [c.c_char_p, c.c_char_p, c.c_uint32, i, p, s, i, c.POINTER(p)]
        self.lib.hybm_roce_read.argtypes = [p, p, s, p]
        self.lib.hybm_roce_close.argtypes = [p]
        self.lib.hybm_roce_serve_rows.argtypes = [i, p, c.POINTER(_HostTable), s, p, s]
        self.pack_rows = self.lib.hybm_roce_pack_rows
        self.pack_rows.argtypes = [p, p, s, p, s, s]
        self.reader = None

    def check(self, rc):
        if rc:
            raise RuntimeError(self.lib.hybm_roce_error().decode())

    def register(self, tensor):
        # Registration is completed by open once both rank descriptors are known.
        return c.c_void_p()

    def connect(self, handle, tensor, info, timeout, *, host):
        rank = info["owner_rank"] if host else 1 - info["owner_rank"]
        if not host:
            self.reader = handle
        self.check(
            self.lib.hybm_roce_open(
                json.dumps(info["table"]).encode(),
                info["name"].encode(),
                rank,
                timeout,
                tensor.data_ptr(),
                tensor.numel(),
                int(host),
                c.byref(handle),
            )
        )

    def serve_rows(self, wire, handle, tables, capacity):
        layout = (_HostTable * len(tables))(*(_HostTable(t.data_ptr(), len(t), t.shape[1]) for t in tables))
        scratch = (c.c_int32 * capacity)()
        # CDLL releases the GIL for the entire series of fixed-layout batches.
        self.check(self.lib.hybm_roce_serve_rows(wire.fileno(), handle, layout, len(tables), scratch, capacity))

    def read(self, remote, size, stream):
        self.check(self.lib.hybm_roce_read(self.reader, remote, size, stream))

    def deregister(self, handle):
        if handle:
            self.check(self.lib.hybm_roce_close(handle))
            handle.value = None

    def close(self):
        self.deregister(self.reader)
