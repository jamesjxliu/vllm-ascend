# SPDX-License-Identifier: Apache-2.0
"""Standalone immutable Engram owner for A2 MemFabric Host RDMA consumers."""

import argparse
import ctypes
import json
import mmap
import os
import signal
import socketserver
import threading
import uuid
from pathlib import Path

from .engram_host_common import ALIGN, address, align, namespace, open_engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("a2", "a5"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--endpoint", required=True, help="Reachable control IPv4:port")
    parser.add_argument("--engine-endpoint", required=True, help="Distinct reachable MemFabric IPv4:port")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--library-path")
    parser.add_argument("--ready-file")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--listen-port", type=int, choices=range(1, 65536), metavar="PORT")
    options.add_argument("--local-comm-res", help="Device communication resources JSON path")
    parser.add_argument("--fabric", choices=("roce", "ub"), default="roce")
    # Compatibility with the earlier MemFabric probe. HIXL does not require this option.
    parser.add_argument("--timeout-seconds", type=int, default=120, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.backend != "a2" or args.fabric != "roce" or args.local_comm_res:
        parser.error("Host RDMA requires A2 RoCE, device communication resources are unsupported")
    if args.endpoint == args.engine_endpoint or args.timeout_seconds <= 0:
        parser.error("use distinct endpoints and a positive timeout")
    if args.ready_file and not Path(args.ready_file).parent.is_dir():
        raise FileNotFoundError(f"ready-file parent directory does not exist: {Path(args.ready_file).parent}")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("shard-index must be in [0, shard-count)")
    control = address(args.endpoint)
    address(args.engine_endpoint)
    import torch
    import vllm_ascend.ops  # noqa: F401
    from safetensors import safe_open
    from .models.deepseek_v41.engram.shared_rdma import checkpoint_metadata, shard_range, _send, _receive

    torch.set_num_threads(1)
    meta = checkpoint_metadata(args.model)
    root = Path(args.model)
    index = json.loads((root / meta["index_file"]).read_text())["weight_map"]
    shard = dict(index=args.shard_index, count=args.shard_count)
    layout = {}
    total = 0
    for layer, spec in meta["tables"].items():
        start, end = shard_range(spec["rows"], args.shard_index, args.shard_count)
        layout[layer] = (start, end, total)
        total += (end - start) * spec["row_bytes"]
    size = align(total)
    fd = os.memfd_create("engram-host", os.MFD_CLOEXEC)
    os.ftruncate(fd, size + ALIGN)
    mapping = mmap.mmap(fd, size + ALIGN)
    raw = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
    base = align(raw)
    for layer, (start, end, offset) in layout.items():
        spec = meta["tables"][layer]
        keys = [f"layers.{layer}.engram.embed.{name}" for name in ("weight", "scale")]
        with safe_open(root / index[keys[0]], framework="pt", device="cpu") as w, safe_open(
            root / index[keys[1]], framework="pt", device="cpu"
        ) as s:
            codes, scales = w.get_slice(keys[0]), s.get_slice(keys[1])
            for i in range(start, end, 1 << 18):
                j = min(end, i + (1 << 18))
                packed = torch.cat([x[i:j].contiguous().view(torch.uint8) for x in (codes, scales)], dim=1)
                ctypes.memmove(base + offset + (i - start) * spec["row_bytes"], packed.data_ptr(), packed.numel())
    generation = uuid.uuid4().hex
    ready = dict(stage="POOL_READY", generation=generation, endpoint=args.endpoint, metadata=meta,
                 shard=shard, table_bytes=total)
    stop = threading.Event()

    class Attach(socketserver.BaseRequestHandler):
        def handle(self):
            wire = self.request
            wire.settimeout(args.timeout_seconds)
            msg = _receive(wire)
            if msg.get("op") != "attach_host" or msg.get("metadata") != meta:
                _send(wire, {"error": "checkpoint or protocol mismatch"})
                return
            _send(wire, dict(ready, engine=args.engine_endpoint, base=base, layout=layout, namespace=namespace(),
                             mapping=[os.getpid(), fd, os.fstat(fd).st_ino, base - raw]))
            wire.settimeout(None)
            try:
                if _receive(wire) == dict(op="close", generation=generation):
                    _send(wire, {"closed": True})
            except ConnectionError:
                print("Host reader disconnected", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    class OwnerServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        request_queue_size = 128

    with OwnerServer(control, Attach) as server:
        lib = open_engine(args.library_path, args.engine_endpoint, args.listen_port, args.timeout_seconds, base, size)
        try:
            server.timeout = 0.25
            if args.ready_file:
                path = Path(args.ready_file)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(ready))
                tmp.replace(path)
            print(json.dumps(ready), flush=True)
            while not stop.is_set():
                server.handle_request()
        finally:
            server.server_close()
            lib.mf_close()
            mapping.close()
            os.close(fd)
    print("POOL_CLOSED", flush=True)


if __name__ == "__main__":
    main()
