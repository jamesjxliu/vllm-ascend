// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include "smem.h"
#include "smem_trans.h"

namespace {
struct Peer {
    const char *url;
    uintptr_t base;
    int64_t first;
    int64_t end;
};

struct Request {
    const Peer *peers;
    int32_t peerCount;
    int32_t count;
    int32_t width;
    int32_t timeout;
};

// Leave room for outstanding completions in the HCOM one-sided work queue.
constexpr int batchLimit = 128;
struct Engine {
    smem_trans_t handle{};
    void *region{};
    int64_t *ids{};
    uint8_t *rows{};
    std::mutex lock;
    std::condition_variable changed;
    const Request *pending{};
    bool stopping{};
    std::thread thread;

    int Read(const Request &request)
    {
        void *local[batchLimit];
        const void *remote[batchLimit];
        size_t lengths[batchLimit];
        std::memset(rows, 0, size_t(request.count) * request.width);
        for (int p = 0; p < request.peerCount; ++p) {
            const auto &peer = request.peers[p];
            int n = 0;
            for (int i = 0; i < request.count; ++i) {
                const auto id = ids[i];
                if (id < peer.first || id >= peer.end) {
                    continue;
                }
                auto dst = rows + size_t(i) * request.width;
                auto src = reinterpret_cast<const void *>(peer.base + (id - peer.first) * request.width);
                if (!peer.url) {
                    std::memcpy(dst, src, request.width);
                    continue;
                }
                local[n] = dst;
                remote[n] = src;
                lengths[n++] = request.width;
                if (n == batchLimit) {
                    int rc = smem_trans_batch_read(handle, local, peer.url, remote, lengths, n, 0);
                    if (rc) return rc;
                    n = 0;
                }
            }
            if (n) {
                int rc = smem_trans_batch_read(handle, local, peer.url, remote, lengths, n, 0);
                if (rc) return rc;
            }
        }
        return 0;
    }

    void Run()
    {
        std::unique_lock<std::mutex> guard(lock);
        while (true) {
            changed.wait(guard, [this] { return stopping || pending; });
            if (stopping) return;
            auto request = pending;
            guard.unlock();
            int rc = Read(*request);
            if (rc) {
                std::fprintf(stderr, "Engram Host RDMA failed rc=%d, terminating worker before stale H2D\n", rc);
                std::_Exit(70);
            }
            guard.lock();
            pending = nullptr;
            changed.notify_all();
        }
    }
};
Engine engine;
} // namespace

extern "C" int mf_open(const char *url, const char *nic, int timeout, void *region, size_t bytes,
                       int64_t *ids, uint8_t *rows)
{
    if (engine.handle || !region || !bytes) return -1;
    smem_trans_config_t cfg{};
    if (smem_init(0) || smem_trans_config_init(&cfg) || smem_trans_init(0, 0)) return -2;
    cfg.role = rows ? SMEM_TRANS_RECEIVER : SMEM_TRANS_SENDER;
    cfg.dataOpType = SMEMB_DATA_OP_HOST_RDMA;
    cfg.deviceId = 0;
    cfg.initTimeout = timeout;
    if (std::strlen(url) >= sizeof(cfg.url) || std::strlen(nic) >= sizeof(cfg.nic)) return -3;
    std::strcpy(cfg.url, url);
    std::strcpy(cfg.nic, nic);
    engine.handle = smem_trans_create(&cfg, 0);
    if (!engine.handle) return -4;
    if (smem_trans_register_mem(engine.handle, region, bytes, 0)) return -5;
    engine.region = region;
    engine.ids = ids;
    engine.rows = rows;
    if (rows) engine.thread = std::thread([] { engine.Run(); });
    return 0;
}

extern "C" void mf_gather(void *arg)
{
    auto request = static_cast<Request *>(arg);
    std::unique_lock<std::mutex> guard(engine.lock);
    if (engine.pending || engine.stopping) {
        std::fprintf(stderr, "Engram staging overlap or closing engine\n");
        std::_Exit(71);
    }
    engine.pending = request;
    engine.changed.notify_all();
    if (!engine.changed.wait_for(guard, std::chrono::seconds(request->timeout), [] { return !engine.pending; })) {
        std::fprintf(stderr, "Engram Host RDMA timeout, terminating worker before stale H2D\n");
        std::_Exit(72);
    }
}

extern "C" void mf_close()
{
    if (engine.thread.joinable()) {
        {
            std::lock_guard<std::mutex> guard(engine.lock);
            engine.stopping = true;
            engine.changed.notify_all();
        }
        engine.thread.join();
        engine.stopping = false;
    }
    if (engine.handle) {
        if (engine.region) smem_trans_deregister_mem(engine.handle, engine.region);
        smem_trans_destroy(engine.handle, 0);
        engine.handle = nullptr;
        engine.region = nullptr;
    }
    smem_trans_uninit(0);
    smem_uninit();
}
