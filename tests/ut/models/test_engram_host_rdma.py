# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm_ascend.ascend_config import SharedEngramConfig, normalize_engram_config
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.mark.parametrize("transport", ["hixl", "memfabric"])
def test_a2_standalone_launch_config(monkeypatch, transport):
    monkeypatch.setattr("vllm_ascend.ascend_config.get_ascend_device_type", lambda: AscendDeviceType.A2)
    options = dict(endpoints=["192.0.2.1:4500", "192.0.2.2:4500"], capacity=8192, listen_port=4501, timeout_seconds=30)
    if transport != "hixl":
        options["transport"] = transport
    vc = SimpleNamespace(engram_config=None, additional_config={"engram_config": {
        "cpu_offload": True, "dp_shared_memory": True, "standalone_pool": options,
    }})
    normalize_engram_config(vc)
    pool = SharedEngramConfig(**vc.additional_config["shared_engram"])
    assert pool.transport == transport and pool.endpoints == options["endpoints"]
    assert (pool.listen_port, pool.capacity, pool.timeout_seconds) == (4501, 8192, 30)
    assert pool.store_url is None and pool.world_size is None


def test_static_memfabric_does_not_silently_switch_transport():
    options = dict(backend="a2", transport="memfabric", endpoints=["192.0.2.1:4500"])
    with pytest.raises(ValueError, match="store_url"):
        SharedEngramConfig(**options, world_size=8)
    with pytest.raises(ValueError, match="world_size"):
        SharedEngramConfig(**options, store_url="tcp://192.0.2.1:4502")
    pool = SharedEngramConfig(**options, store_url="tcp://192.0.2.1:4502", world_size=8)
    assert pool.world_size == 8


def test_owner_accepts_hixl_arguments(monkeypatch):
    import argparse

    from vllm_ascend import shared_engram_host_rdma, shared_engram_rdma

    class Parsed(Exception):
        pass

    arguments = ["--backend", "a2", "--model", "/model", "--endpoint", "192.0.2.1:4500",
                 "--engine-endpoint", "192.0.2.1:4501"]
    original = argparse.ArgumentParser.parse_args

    def capture(parser):
        raise Parsed(vars(original(parser, arguments)))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    for extra in ([], ["--shard-index", "1", "--shard-count", "2", "--device", "0",
                       "--listen-port", "4502", "--ready-file", "/tmp/ready.json", "--fabric", "roce",
                       "--library-path", "/path/to/transport.so"]):
        arguments.extend(extra)
        with pytest.raises(Parsed) as reference:
            shared_engram_rdma.main()
        with pytest.raises(Parsed) as candidate:
            shared_engram_host_rdma.main()
        actual = candidate.value.args[0]
        assert actual.pop("timeout_seconds") == 120
        assert actual == reference.value.args[0]


@pytest.mark.parametrize("extra", [["--fabric", "ub"], ["--local-comm-res", "/dev/null"], ["--shard-index", "1"]])
def test_owner_rejects_unsupported_settings_before_loading_weights(monkeypatch, extra):
    from vllm_ascend import shared_engram_host_rdma

    monkeypatch.setattr("sys.argv", ["owner", "--backend", "a2", "--model", "/model", "--endpoint",
                                     "192.0.2.1:4500", "--engine-endpoint", "192.0.2.1:4501", *extra])
    with pytest.raises(SystemExit) as exc:
        shared_engram_host_rdma.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("stale", [False, True])
def test_local_owner_attach_checks_memfd(monkeypatch, tmp_path, stale):
    import ctypes
    import importlib.util
    import os
    import sys
    from pathlib import Path
    from types import ModuleType

    import vllm_ascend

    folder = Path(vllm_ascend.__file__).parent / "models/deepseek_v41/engram"
    package = ModuleType("_host_attach_test")
    package.__path__ = [str(folder)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    spec = importlib.util.spec_from_file_location(f"{package.__name__}.host_rdma", folder / "host_rdma.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pool = object.__new__(mod.HostPool)
    pool.meta, pool.layers, pool.specs = {}, ["1"], [{"rows": 2, "row_bytes": 264}]
    pool.wires, pool.maps, pool.peers, pool.timeout = [], [], [(mod.Peer * 1)()], 10
    wire = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 4001))
    monkeypatch.setattr(mod.socket, "create_connection", lambda *_: wire)
    monkeypatch.setattr(mod, "_send", lambda *_: None)
    path = tmp_path / "table"
    path.write_bytes(b"X" * 528)
    with path.open("rb") as owner:
        reply = dict(metadata={}, generation="test", shard=dict(index=0, count=1), engine="127.0.0.1:4002",
                     base=0, namespace=mod.namespace(), table_bytes=528, layout={"1": [0, 2, 0]},
                     mapping=[os.getpid(), owner.fileno(), path.stat().st_ino + int(stale), 0])
        monkeypatch.setattr(mod, "_receive", lambda _: reply)
        if stale:
            with pytest.raises(ValueError, match="stale Engram mapping"):
                pool._attach(["127.0.0.1:4000"])
            assert not pool.maps
            return
        assert pool._attach(["127.0.0.1:4000"]) == "127.0.0.1"
        try:
            peer = pool.peers[0][0]
            assert peer.url is None and (peer.first, peer.end) == (0, 2)
            assert ctypes.string_at(peer.base, 528) == path.read_bytes()
        finally:
            pool.maps[0].close()
