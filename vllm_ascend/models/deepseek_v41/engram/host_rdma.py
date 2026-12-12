# SPDX-License-Identifier: Apache-2.0
"""One serialized Engram lookup stream per A2 worker, including graph replay."""
import atexit
import ctypes as c
import mmap
import os
import socket

import torch

from vllm_ascend.engram_host_common import ALIGN, address, align, namespace, open_engine
from .shared_rdma import _receive, _send, checkpoint_metadata, shard_range


class Peer(c.Structure):
    _fields_ = [("url", c.c_char_p), ("base", c.c_size_t), ("first", c.c_int64), ("end", c.c_int64)]


class Request(c.Structure):
    _fields_ = [("peers", c.POINTER(Peer)), ("peer_count", c.c_int), ("count", c.c_int),
                ("width", c.c_int), ("timeout", c.c_int)]


class HostPool:
    standalone = True
    owner_index = None

    def __init__(self, config, model, device, dtype, layers):
        self.device, self.dtype = device, dtype
        self.capacity = config.capacity
        self.timeout = config.timeout_seconds or 120
        self.wires, self.maps, self.requests = [], [], {}
        self.lib = None
        self.meta = checkpoint_metadata(model)
        self.layers = [str(i) for i in layers]
        self.specs = [self.meta["tables"][i] for i in self.layers]
        self.peers = [(Peer * len(config.endpoints))() for _ in self.layers]
        self.stream = torch.npu.Stream(device=device)
        self.closed = False
        if config.local_comm_res:
            raise ValueError("Host RDMA does not use device communication resources")
        try:
            host = self._attach(config.endpoints)
            size = align(self.capacity * max(t["row_bytes"] for t in self.specs))
            self.ids = torch.empty(self.capacity, device="cpu", dtype=torch.int64, pin_memory=True)
            self.acl = c.CDLL("libascendcl.so")
            self.acl.aclrtHostRegisterV2.argtypes = [c.c_void_p, c.c_uint64, c.c_uint32]
            self.acl.aclrtHostUnregister.argtypes = [c.c_void_p]
            self.acl.aclrtMemcpyAsync.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_int, c.c_void_p]
            # NO_XPU classifies some Torch pinned allocations as HBM. Pin an aligned ordinary host mapping.
            self.region = mmap.mmap(-1, size + ALIGN)
            base = align(c.addressof(c.c_char.from_buffer(self.region)))
            rc = self.acl.aclrtHostRegisterV2(base, size, 0x10000000)
            if rc:
                raise RuntimeError(f"aclrtHostRegisterV2 failed: {rc}")
            self.base = base
            # All local workers receive the same HIXL listen_port. Host NICs share an IP.
            port = config.listen_port
            if port is not None:
                # DP groups can both expose logical devices 0..TP-1.
                if torch.distributed.is_initialized():
                    port += torch.distributed.get_rank()
                else:
                    port += device.index if device.index is not None else torch.npu.current_device()
                if port > 65535:
                    raise ValueError("listen_port plus worker index exceeds 65535")
            self.lib = open_engine(config.library_path, f"{host}:0", port, self.timeout,
                                   base, size, self.ids.data_ptr(), base)
            self.acl.aclrtLaunchHostFunc.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p]
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _attach(self, endpoints):
        seen = set()
        local_host = None
        for endpoint in endpoints:
            wire = socket.create_connection(address(endpoint), self.timeout)
            try:
                _send(wire, dict(op="attach_host", metadata=self.meta))
                reply = _receive(wire)
                if reply.get("metadata") != self.meta or not reply.get("generation"):
                    raise ValueError(f"Host Engram attach failed at {endpoint}")
            except BaseException:
                wire.close()
                raise
            self.wires.append((wire, reply["generation"]))
            shard = reply["shard"]
            index, count = shard["index"], shard["count"]
            if count != len(endpoints) or index in seen:
                raise ValueError("inconsistent Engram shard set")
            seen.add(index)
            url, base = reply["engine"].encode(), reply["base"]
            address(reply["engine"])
            if reply["namespace"] == namespace():
                pid, fd, inode, delta = reply["mapping"]
                with open(f"/proc/{int(pid)}/fd/{int(fd)}", "rb") as source:
                    info = os.fstat(source.fileno())
                    if info.st_ino != inode or not 0 <= delta < ALIGN or info.st_size < delta + reply["table_bytes"]:
                        raise ValueError("stale Engram mapping")
                    mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY)
                self.maps.append(mapping)
                base = c.addressof(c.c_char.from_buffer(mapping)) + delta
                url = None
            else:
                local_host = wire.getsockname()[0]
            for slot, layer in enumerate(self.layers):
                first, last, offset = reply["layout"][layer]
                spec = self.specs[slot]
                if (first, last) != shard_range(spec["rows"], index, count):
                    raise ValueError("unexpected Engram shard boundary")
                if offset < 0 or offset + (last - first) * spec["row_bytes"] > reply["table_bytes"]:
                    raise ValueError("Engram table exceeds registered region")
                self.peers[slot][index] = Peer(url, base + offset, first, last)
        return local_host or self.wires[0][0].getsockname()[0]

    def owner_range(self, slot):
        return 0, 0

    def weights(self, slot):
        scale = torch.uint8 if self.dtype == torch.float8_e4m3fn else torch.float32
        return (torch.empty((0, 256), device="cpu", dtype=self.dtype),
                torch.empty((0, 8), device="cpu", dtype=scale))

    def finish_load(self, slot, error):
        if error:
            raise RuntimeError(error)

    def gather(self, slot, ids):
        n = ids.numel()
        if self.closed or not 0 < n <= self.capacity or ids.dtype != torch.int64:
            raise ValueError("invalid Host Engram gather")
        width = self.specs[slot]["row_bytes"]
        key = slot, n
        if key not in self.requests:
            group = self.peers[slot]
            self.requests[key] = Request(group, len(group), n, width, self.timeout)
        self.ids[:n].copy_(ids.reshape(-1), non_blocking=True)
        stream = torch.npu.current_stream(self.device).npu_stream
        rc = self.acl.aclrtLaunchHostFunc(stream, self.lib.mf_gather, c.byref(self.requests[key]))
        if rc:
            raise RuntimeError(f"Engram Host callback launch failed: {rc}")
        raw = torch.empty(n * width, device=self.device, dtype=torch.uint8)
        rc = self.acl.aclrtMemcpyAsync(raw.data_ptr(), raw.numel(), self.base, raw.numel(), 1, stream)
        if rc:
            raise RuntimeError(f"Engram H2D failed: {rc}")
        return raw

    def lookup(self, slot, indices, out, head_start, local_heads, vocab_start, vocab_end):
        from vllm_ascend.ops.triton.engram_lookup import dequantize_packed_engram

        caller = torch.npu.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.npu.stream(self.stream):
            ids = indices[:, head_start:head_start + local_heads].reshape(-1).long()
            ids = torch.where((ids >= vocab_start) & (ids < vocab_end), ids, -1)
            spec = self.specs[slot]
            for start in range(0, ids.numel(), self.capacity):
                part = ids[start:start + self.capacity]
                raw = self.gather(slot, part)
                dst = out.view(-1, 256)[start:start + part.numel()]
                dequantize_packed_engram(raw, dst, part.numel(), spec["row_bytes"],
                                         spec["scale_dtype"], spec["code_dtype"])
        caller.wait_stream(self.stream)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.lib:
            torch.npu.synchronize(self.device)
            self.lib.mf_close()
        if hasattr(self, "base"):
            self.acl.aclrtHostUnregister(self.base)
            self.region.close()
        for mapping in self.maps:
            mapping.close()
        for wire, generation in self.wires:
            try:
                _send(wire, dict(op="close", generation=generation))
                _receive(wire)
            finally:
                wire.close()
        atexit.unregister(self.close)
