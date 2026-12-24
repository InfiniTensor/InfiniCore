#include "infinirt.h"
#include "infinirt_prof.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr size_t kMaxRanks = 16;
constexpr size_t kRingCap = 16384;     // 16384 * 64B = 1 MB per rank (allocated only when enabled)
constexpr size_t kAsyncPoolCap = 2048; // holds >4 full steps of Rank-0 GPU hardware events without mid-step drain

const char *catName(uint8_t cat) {
    static const char *kNames[INFINI_PROF_CAT_COUNT] = {
        "flash_mla",
        "moe_route",
        "mtp_branch",
        "nsa_attn",
        "mamba_state",
        "comm_wait",
        "async_complete",
        "kernel_launch",
        "lowprec_hit",
        "quant_dequant",
        "state_cache",
        "dynamic_shape",
        "chunk_comm",
        "step",
    };
    return cat < INFINI_PROF_CAT_COUNT ? kNames[cat] : "unknown";
}

const char *layerName(uint8_t layer) {
    static const char *kNames[5] = {
        "runtime",
        "op_dispatch",
        "comm_lib",
        "driver_uva",
        "device_trace",
    };
    return layer < 5 ? kNames[layer] : "unknown";
}

const char *tsSrcName(uint8_t src) {
    static const char *kNames[3] = {
        "host_steady_clock_ns",
        "driver_uva_memop_hw_ns",
        "device_event_hw_ns",
    };
    return src < 3 ? kNames[src] : "unknown";
}

struct alignas(64) ProfEvent {
    uint64_t ts_ns;   // 8
    uint64_t dur_ns;  // 8 (full 64-bit ns: never overflows even for >10s prefill steps!)
    uint32_t step_id; // 4
    uint32_t flags;   // 4
    int32_t arg0;     // 4
    int32_t arg1;     // 4
    int32_t arg2;     // 4
    uint8_t cat;      // 1
    uint8_t layer;    // 1
    uint8_t ts_src;   // 1
    uint8_t rank;     // 1
    const char *tag;  // 8 -> total 48B padded to 64B cache line
};
static_assert(sizeof(ProfEvent) == 64, "ProfEvent must fit in one 64-byte cache line");

struct CatStat {
    std::atomic<uint64_t> count{0};
    std::atomic<uint64_t> total_dur_ns{0};
    std::atomic<uint64_t> decode_count{0};
    std::atomic<uint64_t> decode_dur_ns{0};
    // True GPU hardware event timing accumulators (from infinirtEventElapsedTime)
    std::atomic<uint64_t> gpu_count{0};
    std::atomic<uint64_t> gpu_dur_ns{0};
    std::atomic<uint64_t> decode_gpu_count{0};
    std::atomic<uint64_t> decode_gpu_dur_ns{0};
    std::atomic<uint64_t> hit{0};
    std::atomic<uint64_t> miss{0};
    std::atomic<uint32_t> layer_mask{0};
    std::atomic<uint32_t> ts_mask{0};
};

struct alignas(64) PerRankRing {
    std::atomic<uint64_t> write_idx{0};
    std::unique_ptr<ProfEvent[]> events;
    CatStat stats[INFINI_PROF_CAT_COUNT];
};

struct AsyncSlot {
    infinirtEvent_t start_ev = nullptr;
    infinirtEvent_t end_ev = nullptr;
    uint64_t ts_ns = 0;
    uint32_t step_id = 0;
    uint8_t cat = 0;
    uint8_t layer = 0;
    uint8_t is_prefill = 0;
    uint8_t state = 0; // 0=free, 1=started, 2=ended(pending query)
    int32_t arg0 = 0;
    int32_t arg1 = 0;
    int32_t arg2 = 0;
    const char *tag = nullptr;
};

struct TagGpuStat {
    uint64_t count = 0;
    uint64_t dur_ns = 0;
    uint64_t decode_count = 0;
    uint64_t decode_dur_ns = 0;
};

class SpecProfState {
public:
    int mode = 0; // 0=off, 1=full, 2=sample
    int sample_rate = 16;
    uint8_t active_flag = 0;
    std::atomic<uint8_t> cur_is_prefill{0};
    std::atomic<uint32_t> cur_step_id{0};
    std::string out_path;
    PerRankRing rings[kMaxRanks];

    // Rank-0 non-blocking GPU hardware event ring (pre-created once, drained at EndStep/atexit)
    std::mutex async_mu;
    bool async_init = false;
    infiniDevice_t async_dev_type = INFINI_DEVICE_CPU;
    size_t async_head = 0;
    size_t async_tail = 0;
    AsyncSlot async_slots[kAsyncPoolCap];
    std::map<std::string, TagGpuStat> tag_gpu_stats;
    std::atomic<int> pending_comm_slot{-1};
    std::mutex host_tag_mu;
    std::map<std::string, TagGpuStat> host_tag_stats;

    std::atomic<bool> flushed{false};

    SpecProfState() {
        const char *env = std::getenv("INFINI_SPEC_PROF");
        if (env == nullptr || env[0] == '\0') {
            env = std::getenv("INFINILM_SPEC_PROF");
        }
        if (env != nullptr) {
            if (std::strcmp(env, "full") == 0 || std::strcmp(env, "1") == 0) {
                mode = 1;
            } else if (std::strcmp(env, "sample") == 0) {
                mode = 2;
            }
        }
        const char *sr = std::getenv("INFINI_SPEC_PROF_SAMPLE_RATE");
        if (sr == nullptr || sr[0] == '\0') {
            sr = std::getenv("INFINILM_SPEC_PROF_SAMPLE_RATE");
        }
        if (sr != nullptr && sr[0] != '\0') {
            int v = std::atoi(sr);
            if (v >= 1) {
                sample_rate = v;
            }
        }
        const char *out = std::getenv("INFINI_SPEC_PROF_OUT");
        if (out == nullptr || out[0] == '\0') {
            out = std::getenv("INFINILM_SPEC_PROF_OUT");
        }
        if (out != nullptr && out[0] != '\0') {
            out_path = out;
        }
        if (mode != 0) {
            for (size_t r = 0; r < kMaxRanks; ++r) {
                rings[r].events = std::make_unique<ProfEvent[]>(kRingCap);
            }
            active_flag = (mode == 1) ? 1 : 0;
        }
    }

    ~SpecProfState() {
        flush();
    }

    static uint64_t nowNs() noexcept {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
    }

    void record(uint8_t cat, uint8_t layer, uint8_t ts_src,
                int rank, uint64_t ts_ns, uint64_t dur_ns,
                int32_t arg0, int32_t arg1, int32_t arg2,
                uint32_t flags, const char *tag) noexcept {
        if (mode == 0 || cat >= INFINI_PROF_CAT_COUNT) {
            return;
        }
        if (rank < 0) {
            int dev_id = 0;
            if (infinirtGetDevice(nullptr, &dev_id) == INFINI_STATUS_SUCCESS && dev_id >= 0) {
                rank = dev_id;
            } else {
                rank = 0;
            }
        }
        const size_t r = static_cast<size_t>(rank) & (kMaxRanks - 1);
        auto &ring = rings[r];
        if (!ring.events) {
            return;
        }
        const bool is_pre = (cur_is_prefill.load(std::memory_order_relaxed) != 0);
        const uint64_t idx = ring.write_idx.fetch_add(1, std::memory_order_relaxed);
        ProfEvent &ev = ring.events[idx & (kRingCap - 1)];
        ev.ts_ns = ts_ns;
        ev.dur_ns = dur_ns;
        ev.step_id = cur_step_id.load(std::memory_order_relaxed);
        ev.flags = flags;
        ev.arg0 = arg0;
        ev.arg1 = arg1;
        ev.arg2 = arg2;
        ev.cat = cat;
        ev.layer = layer;
        ev.ts_src = ts_src;
        ev.rank = static_cast<uint8_t>(r);
        ev.tag = tag ? tag : "";

        auto &st = ring.stats[cat];
        if (ts_src == INFINI_PROF_TS_DEVICE_EVENT) {
            st.gpu_count.fetch_add(1, std::memory_order_relaxed);
            st.gpu_dur_ns.fetch_add(dur_ns, std::memory_order_relaxed);
            if (!is_pre) {
                st.decode_gpu_count.fetch_add(1, std::memory_order_relaxed);
                st.decode_gpu_dur_ns.fetch_add(dur_ns, std::memory_order_relaxed);
            }
            // For ASYNC_COMPLETE, also count as primary event count
            if (cat == INFINI_PROF_ASYNC_COMPLETE) {
                st.count.fetch_add(1, std::memory_order_relaxed);
                st.total_dur_ns.fetch_add(dur_ns, std::memory_order_relaxed);
                if (!is_pre) {
                    st.decode_count.fetch_add(1, std::memory_order_relaxed);
                    st.decode_dur_ns.fetch_add(dur_ns, std::memory_order_relaxed);
                }
            }
        } else {
            st.count.fetch_add(1, std::memory_order_relaxed);
            st.total_dur_ns.fetch_add(dur_ns, std::memory_order_relaxed);
            if (!is_pre) {
                st.decode_count.fetch_add(1, std::memory_order_relaxed);
                st.decode_dur_ns.fetch_add(dur_ns, std::memory_order_relaxed);
            }
        }
        st.layer_mask.fetch_or(1u << (layer & 7u), std::memory_order_relaxed);
        st.ts_mask.fetch_or(1u << (ts_src & 7u), std::memory_order_relaxed);
        if (cat == INFINI_PROF_LOWPREC_HIT) {
            if (arg2 != 0) {
                st.hit.fetch_add(1, std::memory_order_relaxed);
            } else {
                st.miss.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (cat == INFINI_PROF_KERNEL_LAUNCH && tag != nullptr && std::strncmp(tag, "batch_submit_", 13) == 0) {
            std::lock_guard<std::mutex> lk(host_tag_mu);
            auto &ht = host_tag_stats[tag];
            ht.count += 1;
            ht.dur_ns += dur_ns;
            if (!is_pre) {
                ht.decode_count += 1;
                ht.decode_dur_ns += dur_ns;
            }
        }
    }

    // Drain completed GPU hardware events in FIFO order (strictly non-blocking via infinirtEventQuery)
    void drainAsyncLocked() noexcept {
        if (!async_init) {
            return;
        }
        while (async_head < async_tail) {
            AsyncSlot &s = async_slots[async_head % kAsyncPoolCap];
            if (s.state == 0) {
                ++async_head;
                continue;
            }
            if (s.state == 1) {
                // Still recording on GPU worker; stop FIFO drain here
                break;
            }
            infinirtEventStatus_t status = INFINIRT_EVENT_NOT_READY;
            if (infinirtEventQuery(s.end_ev, &status) != INFINI_STATUS_SUCCESS ||
                status != INFINIRT_EVENT_COMPLETE) {
                break;
            }
            float ms = 0.0f;
            if (infinirtEventElapsedTime(&ms, s.start_ev, s.end_ev) == INFINI_STATUS_SUCCESS && ms >= 0.0f && ms < 60000.0f) {
                const uint64_t ns = static_cast<uint64_t>(ms * 1.0e6f);
                // Attribute GPU hardware execution time to BOTH the target category and per-tag table
                auto &ring = rings[0];
                if (s.cat < INFINI_PROF_CAT_COUNT) {
                    auto &st = ring.stats[s.cat];
                    st.gpu_count.fetch_add(1, std::memory_order_relaxed);
                    st.gpu_dur_ns.fetch_add(ns, std::memory_order_relaxed);
                    if (s.is_prefill == 0) {
                        st.decode_gpu_count.fetch_add(1, std::memory_order_relaxed);
                        st.decode_gpu_dur_ns.fetch_add(ns, std::memory_order_relaxed);
                    }
                    st.layer_mask.fetch_or(1u << INFINI_PROF_LAYER_DEVICE_TRACE, std::memory_order_relaxed);
                    st.ts_mask.fetch_or(1u << INFINI_PROF_TS_DEVICE_EVENT, std::memory_order_relaxed);
                }
                // Also record into ASYNC_COMPLETE category (Item #7)
                record(INFINI_PROF_ASYNC_COMPLETE, INFINI_PROF_LAYER_DEVICE_TRACE,
                       INFINI_PROF_TS_DEVICE_EVENT, 0, s.ts_ns, ns,
                       s.arg0, s.arg1, s.arg2, s.cat, s.tag);
                if (s.tag != nullptr && s.tag[0] != '\0') {
                    auto &tg = tag_gpu_stats[s.tag];
                    tg.count += 1;
                    tg.dur_ns += ns;
                    if (s.is_prefill == 0) {
                        tg.decode_count += 1;
                        tg.decode_dur_ns += ns;
                    }
                }
            }
            s.state = 0;
            ++async_head;
        }
    }

    int asyncBegin(int rank, infinirtStream_t stream, uint8_t cat, uint8_t layer,
                   int32_t arg0, int32_t arg1, int32_t arg2, const char *tag) noexcept {
        if (mode == 0 || active_flag == 0 || rank != 0) {
            return -1;
        }
        std::lock_guard<std::mutex> lk(async_mu);
        if (!async_init) {
            infiniDevice_t dev_t = INFINI_DEVICE_CPU;
            int dev_i = 0;
            if (infinirtGetDevice(&dev_t, &dev_i) == INFINI_STATUS_SUCCESS) {
                async_dev_type = dev_t;
            }
            for (size_t i = 0; i < kAsyncPoolCap; ++i) {
                if (infinirtEventCreate(&async_slots[i].start_ev) != INFINI_STATUS_SUCCESS ||
                    infinirtEventCreate(&async_slots[i].end_ev) != INFINI_STATUS_SUCCESS) {
                    return -1;
                }
                async_slots[i].state = 0;
            }
            async_init = true;
        }
        if (async_tail - async_head >= kAsyncPoolCap - 1) {
            drainAsyncLocked();
            if (async_tail - async_head >= kAsyncPoolCap - 1) {
                return -1;
            }
        }
        const size_t idx = async_tail % kAsyncPoolCap;
        ++async_tail;
        AsyncSlot &s = async_slots[idx];
        s.ts_ns = nowNs();
        s.step_id = cur_step_id.load(std::memory_order_relaxed);
        s.cat = cat;
        s.layer = layer;
        s.is_prefill = cur_is_prefill.load(std::memory_order_relaxed);
        s.arg0 = arg0;
        s.arg1 = arg1;
        s.arg2 = arg2;
        s.tag = tag;
        if (infinirtEventRecord(s.start_ev, stream) == INFINI_STATUS_SUCCESS) {
            s.state = 1;
            return static_cast<int>(idx);
        }
        s.state = 0;
        return -1;
    }

    void asyncEnd(int slot, infinirtStream_t stream) noexcept {
        if (slot < 0 || static_cast<size_t>(slot) >= kAsyncPoolCap) {
            return;
        }
        std::lock_guard<std::mutex> lk(async_mu);
        if (!async_init) {
            return;
        }
        AsyncSlot &s = async_slots[static_cast<size_t>(slot)];
        if (s.state != 1) {
            return;
        }
        if (infinirtEventRecord(s.end_ev, stream) == INFINI_STATUS_SUCCESS) {
            s.state = 2;
        } else {
            s.state = 0;
        }
    }

    void drainFromCoordinator() noexcept {
        const int orphan = pending_comm_slot.exchange(-1, std::memory_order_acq_rel);
        std::lock_guard<std::mutex> lk(async_mu);
        if (orphan >= 0 && static_cast<size_t>(orphan) < kAsyncPoolCap) {
            async_slots[static_cast<size_t>(orphan)].state = 0;
        }
        if (!async_init || async_head >= async_tail) {
            return;
        }
        infiniDevice_t prev_t = INFINI_DEVICE_CPU;
        int prev_id = 0;
        const bool had_prev = (infinirtGetDevice(&prev_t, &prev_id) == INFINI_STATUS_SUCCESS);
        const bool need_switch = (async_dev_type != INFINI_DEVICE_CPU) &&
                                 (!had_prev || prev_t != async_dev_type || prev_id != 0);
        if (need_switch) {
            infinirtSetDevice(async_dev_type, 0);
        }
        drainAsyncLocked();
        if (need_switch && had_prev) {
            infinirtSetDevice(prev_t, prev_id);
        }
    }

    void flush() {
        if (mode == 0 || out_path.empty()) {
            return;
        }
        if (flushed.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        active_flag = 0;
        drainFromCoordinator();

        std::vector<ProfEvent> all;
        size_t est = 0;
        for (size_t r = 0; r < kMaxRanks; ++r) {
            const uint64_t w = rings[r].write_idx.load(std::memory_order_acquire);
            est += static_cast<size_t>(std::min<uint64_t>(w, kRingCap));
        }
        all.reserve(est);

        std::map<std::string, uint64_t> dyn_shapes;
        for (size_t r = 0; r < kMaxRanks; ++r) {
            if (!rings[r].events) {
                continue;
            }
            const uint64_t w = rings[r].write_idx.load(std::memory_order_acquire);
            const uint64_t n = std::min<uint64_t>(w, kRingCap);
            const uint64_t start = (w > kRingCap) ? (w - kRingCap) : 0;
            for (uint64_t i = start; i < start + n; ++i) {
                const ProfEvent &ev = rings[r].events[i & (kRingCap - 1)];
                all.push_back(ev);
                if (ev.cat == INFINI_PROF_DYNAMIC_SHAPE) {
                    char key[96];
                    std::snprintf(key, sizeof(key), "%s:M=%d,N=%d,K=%d",
                                  ev.tag ? ev.tag : "shape", ev.arg0, ev.arg1, ev.arg2);
                    dyn_shapes[key] += 1;
                }
            }
        }

        std::sort(all.begin(), all.end(), [](const ProfEvent &a, const ProfEvent &b) {
            return a.ts_ns < b.ts_ns;
        });

        {
            std::ofstream ofs(out_path, std::ios::out | std::ios::trunc);
            if (ofs.is_open()) {
                char line[512];
                for (const auto &ev : all) {
                    const int len = std::snprintf(
                        line, sizeof(line),
                        "{\"cat\":\"%s\",\"layer\":\"%s\",\"ts_src\":\"%s\",\"rank\":%u,"
                        "\"step\":%u,\"ts_ns\":%llu,\"dur_us\":%.3f,"
                        "\"arg0\":%d,\"arg1\":%d,\"arg2\":%d,\"flags\":%u,\"tag\":\"%s\"}\n",
                        catName(ev.cat), layerName(ev.layer), tsSrcName(ev.ts_src),
                        static_cast<unsigned>(ev.rank), ev.step_id,
                        static_cast<unsigned long long>(ev.ts_ns),
                        static_cast<double>(ev.dur_ns) * 1.0e-3,
                        ev.arg0, ev.arg1, ev.arg2, ev.flags, ev.tag ? ev.tag : "");
                    if (len > 0) {
                        ofs.write(line, std::min<size_t>(static_cast<size_t>(len), sizeof(line) - 1));
                    }
                }
            }
        }

        const std::string sum_path = out_path + ".summary.json";
        std::ofstream sfs(sum_path, std::ios::out | std::ios::trunc);
        if (sfs.is_open()) {
            sfs << "{\n";
            sfs << "  \"mode\": \"" << (mode == 1 ? "full" : "sample") << "\",\n";
            sfs << "  \"sample_rate\": " << sample_rate << ",\n";
            sfs << "  \"total_steps\": " << cur_step_id.load(std::memory_order_relaxed) << ",\n";
            sfs << "  \"buffered_events\": " << all.size() << ",\n";
            sfs << "  \"categories\": {\n";
            for (int c = 0; c < INFINI_PROF_CAT_COUNT; ++c) {
                uint64_t cnt = 0, dur_ns = 0, d_cnt = 0, d_dur_ns = 0;
                uint64_t g_cnt = 0, g_dur_ns = 0, dg_cnt = 0, dg_dur_ns = 0;
                uint64_t hit = 0, miss = 0;
                uint32_t lmask = 0, tmask = 0;
                for (size_t r = 0; r < kMaxRanks; ++r) {
                    const auto &st = rings[r].stats[c];
                    cnt += st.count.load(std::memory_order_relaxed);
                    dur_ns += st.total_dur_ns.load(std::memory_order_relaxed);
                    d_cnt += st.decode_count.load(std::memory_order_relaxed);
                    d_dur_ns += st.decode_dur_ns.load(std::memory_order_relaxed);
                    g_cnt += st.gpu_count.load(std::memory_order_relaxed);
                    g_dur_ns += st.gpu_dur_ns.load(std::memory_order_relaxed);
                    dg_cnt += st.decode_gpu_count.load(std::memory_order_relaxed);
                    dg_dur_ns += st.decode_gpu_dur_ns.load(std::memory_order_relaxed);
                    hit += st.hit.load(std::memory_order_relaxed);
                    miss += st.miss.load(std::memory_order_relaxed);
                    lmask |= st.layer_mask.load(std::memory_order_relaxed);
                    tmask |= st.ts_mask.load(std::memory_order_relaxed);
                }
                const double total_ms = static_cast<double>(dur_ns) * 1.0e-6;
                const double avg_us = cnt > 0 ? (static_cast<double>(dur_ns) * 1.0e-3 / static_cast<double>(cnt)) : 0.0;
                const double d_avg_us = d_cnt > 0 ? (static_cast<double>(d_dur_ns) * 1.0e-3 / static_cast<double>(d_cnt)) : 0.0;
                const double g_avg_us = g_cnt > 0 ? (static_cast<double>(g_dur_ns) * 1.0e-3 / static_cast<double>(g_cnt)) : 0.0;
                const double dg_avg_us = dg_cnt > 0 ? (static_cast<double>(dg_dur_ns) * 1.0e-3 / static_cast<double>(dg_cnt)) : 0.0;
                sfs << "    \"" << catName(static_cast<uint8_t>(c)) << "\": {"
                    << "\"count\": " << cnt
                    << ", \"total_ms\": " << total_ms
                    << ", \"avg_us\": " << avg_us
                    << ", \"decode_count\": " << d_cnt
                    << ", \"decode_avg_us\": " << d_avg_us
                    << ", \"gpu_samples\": " << g_cnt
                    << ", \"gpu_avg_us\": " << g_avg_us
                    << ", \"decode_gpu_samples\": " << dg_cnt
                    << ", \"decode_gpu_avg_us\": " << dg_avg_us;
                if (c == INFINI_PROF_LOWPREC_HIT) {
                    const double hr = (hit + miss) > 0 ? (100.0 * static_cast<double>(hit) / static_cast<double>(hit + miss)) : 0.0;
                    sfs << ", \"hit\": " << hit << ", \"miss\": " << miss << ", \"hit_rate_pct\": " << hr;
                }
                sfs << ", \"layers\": [";
                bool first = true;
                for (uint8_t l = 0; l < 5; ++l) {
                    if (lmask & (1u << l)) {
                        if (!first) sfs << ", ";
                        sfs << "\"" << layerName(l) << "\"";
                        first = false;
                    }
                }
                sfs << "], \"ts_sources\": [";
                first = true;
                for (uint8_t t = 0; t < 3; ++t) {
                    if (tmask & (1u << t)) {
                        if (!first) sfs << ", ";
                        sfs << "\"" << tsSrcName(t) << "\"";
                        first = false;
                    }
                }
                sfs << "]}";
                if (c + 1 < INFINI_PROF_CAT_COUNT) sfs << ",";
                sfs << "\n";
            }
            sfs << "  },\n";
            sfs << "  \"gpu_kernel_by_tag\": {\n";
            {
                size_t ti = 0;
                for (const auto &kv : tag_gpu_stats) {
                    const auto &tg = kv.second;
                    const double g_avg = tg.count > 0 ? (static_cast<double>(tg.dur_ns) * 1.0e-3 / static_cast<double>(tg.count)) : 0.0;
                    const double dg_avg = tg.decode_count > 0 ? (static_cast<double>(tg.decode_dur_ns) * 1.0e-3 / static_cast<double>(tg.decode_count)) : 0.0;
                    sfs << "    \"" << kv.first << "\": {"
                        << "\"gpu_samples\": " << tg.count
                        << ", \"gpu_total_ms\": " << (static_cast<double>(tg.dur_ns) * 1.0e-6)
                        << ", \"gpu_avg_us\": " << g_avg
                        << ", \"decode_gpu_samples\": " << tg.decode_count
                        << ", \"decode_gpu_avg_us\": " << dg_avg << "}";
                    if (++ti < tag_gpu_stats.size()) sfs << ",";
                    sfs << "\n";
                }
            }
            sfs << "  },\n";
            sfs << "  \"host_stat_by_tag\": {\n";
            {
                std::lock_guard<std::mutex> lk(host_tag_mu);
                size_t hi = 0;
                for (const auto &kv : host_tag_stats) {
                    const auto &ht = kv.second;
                    const double avg = ht.count > 0 ? (static_cast<double>(ht.dur_ns) * 1.0e-3 / static_cast<double>(ht.count)) : 0.0;
                    const double d_avg = ht.decode_count > 0 ? (static_cast<double>(ht.decode_dur_ns) * 1.0e-3 / static_cast<double>(ht.decode_count)) : 0.0;
                    sfs << "    \"" << kv.first << "\": {"
                        << "\"count\": " << ht.count
                        << ", \"avg_us\": " << avg
                        << ", \"decode_count\": " << ht.decode_count
                        << ", \"decode_avg_us\": " << d_avg << "}";
                    if (++hi < host_tag_stats.size()) sfs << ",";
                    sfs << "\n";
                }
            }
            sfs << "  },\n";
            sfs << "  \"dynamic_shape_buckets\": {\n";
            size_t bi = 0;
            for (const auto &kv : dyn_shapes) {
                sfs << "    \"" << kv.first << "\": " << kv.second;
                if (++bi < dyn_shapes.size()) sfs << ",";
                sfs << "\n";
            }
            sfs << "  }\n";
            sfs << "}\n";
        }
    }
};

SpecProfState &state() {
    static SpecProfState s;
    return s;
}

} // namespace

__INFINI_C int infinirtSpecProfMode(void) {
    return state().mode;
}

__INFINI_C const uint8_t *infinirtSpecProfActiveFlagPtr(void) {
    return &state().active_flag;
}

__INFINI_C uint64_t infinirtSpecProfNowNs(void) {
    return SpecProfState::nowNs();
}

__INFINI_C int infinirtSpecProfBeginStep(int is_prefill, int num_reqs, int max_seq, uint32_t *out_step_id) {
    auto &s = state();
    if (s.mode == 0) {
        return 0;
    }
    const uint32_t step = s.cur_step_id.fetch_add(1, std::memory_order_relaxed);
    if (out_step_id != nullptr) {
        *out_step_id = step;
    }
    s.cur_is_prefill.store(is_prefill ? 1 : 0, std::memory_order_relaxed);
    const bool rec = (s.mode == 1) || ((step % static_cast<uint32_t>(s.sample_rate)) == 0);
    s.active_flag = rec ? 1 : 0;
    (void)num_reqs;
    (void)max_seq;
    return rec ? 1 : 0;
}

__INFINI_C void infinirtSpecProfEndStep(uint32_t step_id, uint64_t t0_ns,
                                        int is_prefill, int num_reqs, int out_tokens, int max_seq) {
    auto &s = state();
    if (s.mode == 0) {
        return;
    }
    const uint64_t t1 = SpecProfState::nowNs();
    const uint64_t diff = (t1 >= t0_ns) ? (t1 - t0_ns) : 0ULL;
    (void)step_id;
    s.record(INFINI_PROF_STEP, INFINI_PROF_LAYER_RUNTIME, INFINI_PROF_TS_STEADY_CLOCK,
             0, t0_ns, diff, num_reqs, out_tokens, max_seq,
             is_prefill ? 1u : 0u, is_prefill ? "step_prefill" : "step_decode");
    // Step GPU work has already synced to return output_ids -> non-blocking drain completes 100% of pairs!
    s.drainFromCoordinator();
    if (s.mode == 2) {
        s.active_flag = 0;
    }
}

__INFINI_C void infinirtSpecProfRecord(uint8_t cat, uint8_t layer, uint8_t ts_src,
                                       int rank, uint64_t ts_ns, uint64_t dur_ns,
                                       int32_t arg0, int32_t arg1, int32_t arg2,
                                       uint32_t flags, const char *tag) {
    state().record(cat, layer, ts_src, rank, ts_ns, dur_ns, arg0, arg1, arg2, flags, tag);
}

__INFINI_C int infinirtSpecProfAsyncBegin(int rank, infinirtStream_t stream,
                                          uint8_t cat, uint8_t layer,
                                          int32_t arg0, int32_t arg1, int32_t arg2,
                                          const char *tag) {
    return state().asyncBegin(rank, stream, cat, layer, arg0, arg1, arg2, tag);
}

__INFINI_C void infinirtSpecProfAsyncEnd(int slot, infinirtStream_t stream) {
    state().asyncEnd(slot, stream);
}

__INFINI_C void infinirtSpecProfMarkCommDone(int rank, infinirtStream_t stream) {
    auto &s = state();
    if (s.mode == 0 || s.active_flag == 0 || rank != 0) {
        return;
    }
    if (s.pending_comm_slot.load(std::memory_order_relaxed) >= 0) {
        return;
    }
    const int slot = s.asyncBegin(0, stream, INFINI_PROF_COMM_WAIT, INFINI_PROF_LAYER_DEVICE_TRACE,
                                  0, 0, 0, "comm_done_to_next_op");
    if (slot >= 0) {
        int expected = -1;
        if (!s.pending_comm_slot.compare_exchange_strong(expected, slot, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(s.async_mu);
            s.async_slots[static_cast<size_t>(slot)].state = 0;
        }
    }
}

__INFINI_C void infinirtSpecProfOnNextOpStart(int rank, infinirtStream_t stream) {
    auto &s = state();
    if (rank != 0 || s.pending_comm_slot.load(std::memory_order_relaxed) < 0) {
        return;
    }
    const int slot = s.pending_comm_slot.exchange(-1, std::memory_order_acq_rel);
    if (slot >= 0) {
        s.asyncEnd(slot, stream);
    }
}

__INFINI_C void infinirtSpecProfFlush(void) {
    state().flush();
}
