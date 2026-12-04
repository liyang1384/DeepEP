// EP16 2x8P experiment, based on 优化方案/分层通信.md.
#pragma once
#include <cstdint>
#include <kernel_operator.h>
#include <c_api/asc_memory_vector.h>
#include <c_api/asc_simd.h>
#include <c_api/spr/spr.h>
#include <c_api/sys_var/sys_var.h>
#include <deep_ep/impls/ep/dispatch_quant.hpp>

namespace deep_ep { namespace hierarchy {
constexpr uint64_t Base = 256ULL * 1024U * 1024U;
constexpr uint32_t LocalExperts = 40, Hidden = 4096, WeightOffset = 4128, IdentityOffset = 4160;
constexpr uint32_t BodyBytes = 4320, WireBlocks = 9, WireBytes = 4608, SlotBytes = 5120;
constexpr uint32_t Count = 32, Ready = 4128, Prefix = 4640, Experts = 8736, Done = 8928;

__aicore__ inline void load(__ubuf__ uint8_t* ub, __gm__ uint8_t* gm, uint32_t n,
                            uint32_t blocks = 1, uint32_t srcStride = 0, uint32_t dstStride = 0) {
    asc_copy_gm2ub_align(ub, gm, blocks, n, 0U, 0U, false,
        asc_load_l2_cache_mode::NOTALLOC_CLEAN, n + srcStride, ((n + 31U) / 32U) * 32U + dstStride);
}
__aicore__ inline void store(__gm__ uint8_t* gm, __ubuf__ uint8_t* ub, uint32_t n,
                             uint32_t blocks = 1, uint32_t dstStride = 0, uint32_t srcStride = 0) {
    asc_copy_ub2gm_align(gm, ub, blocks, n, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
        n + dstStride, ((n + 31U) / 32U) * 32U + srcStride);
}
__aicore__ inline void m2s(uint32_t id = 0) {
    asc_sync_notify(PIPE_MTE2, PIPE_S, event_t(id)); asc_sync_wait(PIPE_MTE2, PIPE_S, event_t(id));
}
__aicore__ inline void s2m3(uint32_t id = 0) {
    asc_sync_notify(PIPE_S, PIPE_MTE3, event_t(id)); asc_sync_wait(PIPE_S, PIPE_MTE3, event_t(id));
}
__aicore__ inline void m3s(uint32_t id = 0) {
    asc_sync_notify(PIPE_MTE3, PIPE_S, event_t(id)); asc_sync_wait(PIPE_MTE3, PIPE_S, event_t(id));
}
__aicore__ inline bool two(uint32_t s, uint32_t d, bool direct) {
    return !direct && s / 4U != d / 4U && ((s >> 1U) & 1U) != ((d >> 1U) & 1U);
}
__aicore__ inline uint32_t compact(__ubuf__ int32_t* candidates, __ubuf__ int32_t* out,
                                  __ubuf__ uint8_t* mask, uint32_t n) {
    AscendC::LocalTensor<int32_t> input(AscendC::TPosition::VECCALC, uint32_t(uint64_t(candidates)), n);
    AscendC::LocalTensor<int32_t> result(AscendC::TPosition::VECCALC, uint32_t(uint64_t(out)), n);
    AscendC::LocalTensor<uint8_t> selected(AscendC::TPosition::VECCALC, uint32_t(uint64_t(mask)), 256U);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    AscendC::CompareScalar(selected, input, int32_t(-1), AscendC::CMPMODE::NE, n);
    asc_sync_pipe(PIPE_V);
    uint64_t count = 0;
    AscendC::GatherMask(result, input, selected.ReinterpretCast<uint32_t>(), true, n, {1U, 1U, 0U, 0U}, count);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    return uint32_t(count);
}
template<uint32_t B> struct Layout {
    static constexpr uint32_t RouteSlot = ((B * 32U + 479U) / 480U) * 512U;
    static constexpr uint64_t Routes = Base + uint64_t(LocalExperts * 16U * B) * SlotBytes;
    static constexpr uint64_t Mirror = Routes + 16ULL * RouteSlot;
    static constexpr uint64_t Plan = Mirror + uint64_t(B) * SlotBytes;
    static constexpr uint64_t End = Plan + Done + 32U;
};
// Check every flag word in every fragment; never infer readiness from one tail.
__aicore__ inline void wait_flags(__gm__ uint8_t* gm, __ubuf__ uint8_t* scratch,
                                  uint32_t blocks, uint32_t epoch) {
    bool ready = false;
    do {
        load(scratch, gm + 480U, 32U, blocks, 480U);
        m2s();
        auto flags = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
        ready = true;
        for (uint32_t i = 0; i < blocks * 8U; ++i) ready = ready && flags[i] == epoch;
    } while (!ready);
}
template<uint32_t B>
__aicore__ inline void read_routes(__gm__ const uint64_t* peers, uint32_t r, uint32_t s,
                                   uint32_t first, uint32_t count, uint32_t epoch,
                                   __ubuf__ uint8_t* out, __ubuf__ uint8_t* scratch) {
    if (((r >> 1U) & 1U) == ((s >> 1U) & 1U)) {
        auto slot = reinterpret_cast<__gm__ uint8_t*>(peers[s]) + Layout<B>::Routes
                    + uint64_t(s) * Layout<B>::RouteSlot;
        load(out, slot + first * 32U, count * 32U);
        m2s();
    } else {
        auto slot = reinterpret_cast<__gm__ uint8_t*>(peers[s ^ 2U]) + Layout<B>::Routes
                    + uint64_t(s) * Layout<B>::RouteSlot;
        uint32_t t = first, copied = 0U;
        while (copied < count) {
            const uint32_t block = t / 15U, within = t % 15U;
            uint32_t n = 15U - within;
            if (n > count - copied) n = count - copied;
            wait_flags(slot + block * 512U, scratch, 1U, epoch);
            load(out + copied * 32U, slot + block * 512U + within * 32U, n * 32U);
            m2s();
            t += n; copied += n;
        }
    }
}
template<uint32_t B>
__aicore__ inline void run(__gm__ uint8_t* input, __gm__ uint8_t* smooth,
                           __gm__ uint8_t* weights, __gm__ const uint64_t* peers,
                           __gm__ uint8_t* output, __gm__ uint8_t* descriptor,
                           uint32_t r, uint32_t epoch, bool direct) {
    const uint32_t c = asc_get_block_idx();
    if (c >= 56U) return;
    auto scratch = reinterpret_cast<__ubuf__ uint8_t*>(uint64_t(0));
    auto local = reinterpret_cast<__gm__ uint8_t*>(peers[r]);
    auto plan = local + Layout<B>::Plan;
    if (c == 24U + (r ^ 2U)) {
        // This receiver owns route publication independently of source matching.
        auto src = local + Layout<B>::Routes + uint64_t(r) * Layout<B>::RouteSlot;
        auto dst = reinterpret_cast<__gm__ uint8_t*>(peers[r ^ 2U]) + Layout<B>::Routes
                   + uint64_t(r) * Layout<B>::RouteSlot;
        auto words = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
        for (uint32_t block = 0U; block < Layout<B>::RouteSlot / 512U; ++block) {
            uint32_t n = B * 32U - block * 480U;
            if (n > 480U) n = 480U;
            load(scratch, src + block * 480U, n); m2s();
            for (uint32_t j = (n + 3U) / 4U; j < 120U; ++j) words[j] = 0U;
            for (uint32_t j = 120; j < 128U; ++j) words[j] = epoch;
            s2m3(); store(dst + block * 512U, scratch, 512U); m3s();
        }
    }
    if (c < 24U) {
        const uint32_t q = B / 24U, m = B % 24U;
        const uint32_t first = c * q + (c < m ? c : m), n = q + (c < m ? 1U : 0U);
        // UB: probe0, source routes512, relay routes2560; candidate/compaction
        // sections5120..8192; eight packet slots16384..53248.
        auto own = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 512U);
        auto relay = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 2560U);
        auto candidates = reinterpret_cast<__ubuf__ int32_t*>(scratch + 5120U);
        auto lt = reinterpret_cast<__ubuf__ int32_t*>(scratch + 6144U);
        auto rt = reinterpret_cast<__ubuf__ int32_t*>(scratch + 7168U);
        auto mask = scratch + 8192U;
        read_routes<B>(peers, r, r, first, n, epoch, reinterpret_cast<__ubuf__ uint8_t*>(own), scratch);
        const uint32_t lanes = ((n * 8U + 63U) / 64U) * 64U;
        for (uint32_t i = 0; i < lanes; ++i) candidates[i] = -1;
        for (uint32_t t = 0; t < n; ++t) {
            bool mirrored = false;
            for (uint32_t k = 0; k < 8U; ++k) {
                const uint32_t i = t * 8U + k, g = own[i];
                if (g >= 640U) continue;
                if (!two(r, g / LocalExperts, direct)) candidates[i] = int32_t(i);
                else if (!mirrored) { candidates[i] = int32_t(i | 0x40000000U); mirrored = true; }
            }
        }
        const uint32_t ln = compact(candidates, lt, mask, lanes);
        read_routes<B>(peers, r, r ^ 2U, first, n, epoch, reinterpret_cast<__ubuf__ uint8_t*>(relay), scratch);
        for (uint32_t i = 0; i < lanes; ++i) candidates[i] = -1;
        for (uint32_t i = 0; i < n * 8U; ++i)
            if (relay[i] < 640U && two(r ^ 2U, relay[i] / LocalExperts, direct)) candidates[i] = int32_t(i);
        const uint32_t rn = compact(candidates, rt, mask, lanes);
        auto bf16 = scratch + 53248U;
        auto fp32 = scratch + 61440U;
        auto coeff = scratch + 77824U;
        auto work = scratch + 94208U;
        auto half_buf = scratch + 110592U;
        auto body = scratch + 118784U;
        auto scalar = reinterpret_cast<__ubuf__ float*>(scratch + 123136U);
        // One shared row per sender; every destination uses exactly the same
        // device-side quantization, including packets relayed by the pair.
        load(coeff, smooth, Hidden * 4U);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ub::FillBytes(body, 0U, BodyBytes);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        bool busy[8] = {false, false, false, false, false, false, false, false};
        uint32_t slot = 0;
        for (uint32_t phase = 0; phase < 2U; ++phase) {
            auto tasks = phase ? rt : lt;
            const uint32_t size = phase ? rn : ln, s = phase ? r ^ 2U : r;
            uint32_t p = 0;
            while (p < size) {
                const uint32_t t = (uint32_t(tasks[p]) & 0x3fffffffU) / 8U + first;
                if (busy[slot]) { asc_sync_wait(PIPE_MTE3, PIPE_S, event_t(slot)); busy[slot] = false; }
                auto wire = scratch + 16384U + slot * WireBytes;
                if (phase) {
                    auto mirror = local + Layout<B>::Mirror + uint64_t(t) * SlotBytes;
                    wait_flags(mirror, scratch, WireBlocks, epoch);
                    load(wire, mirror, WireBytes);
                    m2s(slot);
                    s2m3(slot);
                } else {
                    load(bf16, input + uint64_t(t) * Hidden * 2U, Hidden * 2U);
                    load(body + WeightOffset, weights + uint64_t(t) * 32U, 32U);
                    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    llquant::PrepareToken(fp32, bf16, Hidden);
                    const float d = llquant::QuantizeExpert(body, fp32, coeff, work, half_buf, scalar, Hidden);
                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                    llquant::StoreScale(body, Hidden, d);
                    auto w = reinterpret_cast<__ubuf__ uint32_t*>(wire);
                    for (uint32_t b = 0; b < WireBlocks; ++b)
                        for (uint32_t j = 0; j < 8U; ++j) w[b * 128U + 120U + j] = epoch;
                    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
                    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
                    ub::PackPayload(wire, body, WireBlocks);
                    asc_sync_notify(PIPE_V, PIPE_MTE3, event_t(slot));
                    asc_sync_wait(PIPE_V, PIPE_MTE3, event_t(slot));
                }
                do {
                    const uint32_t item = uint32_t(tasks[p]), i = item & 0x3fffffffU;
                    const uint32_t g = phase ? relay[i] : own[i];
                    __gm__ uint8_t* dst;
                    if (item & 0x40000000U)
                        dst = reinterpret_cast<__gm__ uint8_t*>(peers[r ^ 2U]) + Layout<B>::Mirror
                              + uint64_t(t) * SlotBytes;
                    else
                        dst = reinterpret_cast<__gm__ uint8_t*>(peers[g / LocalExperts]) + Base
                              + (uint64_t((g % LocalExperts) * 16U + s) * B + t) * SlotBytes;
                    store(dst, wire, WireBytes);
                    ++p;
                } while (p < size && ((uint32_t(tasks[p]) & 0x3fffffffU) / 8U + first) == t);
                asc_sync_notify(PIPE_MTE3, PIPE_S, event_t(slot));
                busy[slot] = true;
                slot = (slot + 1U) % 8U;
            }
        }
        for (uint32_t i = 0; i < 8U; ++i) if (busy[i]) asc_sync_wait(PIPE_MTE3, PIPE_S, event_t(i));
        return;
    }
    const uint32_t s = c < 40U ? c - 24U : c - 40U;
    auto routes = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 512U);
    auto counts = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 5120U);
    auto list = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 8192U);
    read_routes<B>(peers, r, s, 0U, B, epoch, reinterpret_cast<__ubuf__ uint8_t*>(routes), scratch);
    for (uint32_t e = 0; e < 64U; ++e) counts[e] = 0;
    uint32_t hits = 0;
    for (uint32_t t = 0; t < B; ++t) {
        for (uint32_t k = 0; k < 8U; ++k) {
            const uint32_t g = routes[t * 8U + k];
            if (g >= 640U || g / LocalExperts != r) continue;
            const uint32_t e = g % LocalExperts, j = counts[e]++;
            if ((c < 40U && e < 20U) || (c >= 40U && e >= 20U)) {
                list[hits * 4U] = (e * 16U + s) * B + t;
                list[hits * 4U + 1U] = j;
                list[hits * 4U + 2U] = s * B + t;
                list[hits * 4U + 3U] = k;
                ++hits;
            }
        }
    }
    if (c >= 40U) {
        s2m3(); store(plan + Count + s * 256U, reinterpret_cast<__ubuf__ uint8_t*>(counts), 256U); m3s();
        auto marker = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
        for (uint32_t j = 0; j < 8U; ++j) marker[j] = epoch;
        s2m3(); store(plan + Ready + s * 32U, scratch, 32U); m3s();
    }
    if (c == 40U) {
        bool ready = false;
        do {
            load(scratch, plan + Ready, 512U); m2s();
            auto marker = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
            ready = true;
            for (uint32_t i = 0; i < 128U; ++i) ready = ready && marker[i] == epoch;
        } while (!ready);
        auto all = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 32768U);
        auto prefix = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 36864U);
        auto ep = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 40960U);
        load(reinterpret_cast<__ubuf__ uint8_t*>(all), plan + Count, 4096U); m2s();
        for (uint32_t i = 0; i < 1024U; ++i) prefix[i] = 0;
        uint32_t total = 0;
        for (uint32_t e = 0; e < LocalExperts; ++e) {
            ep[e] = total;
            uint32_t sum = 0;
            for (uint32_t u = 0; u < 16U; ++u) { prefix[u * 64U + e] = sum; sum += all[u * 64U + e]; }
            total += sum;
        }
        ep[LocalExperts] = total;
        for (uint32_t i = 41; i < 48U; ++i) ep[i] = 0;
        s2m3(); store(plan + Prefix, reinterpret_cast<__ubuf__ uint8_t*>(prefix), 4096U);
        store(plan + Experts, reinterpret_cast<__ubuf__ uint8_t*>(ep), 192U); m3s();
        auto desc = reinterpret_cast<__ubuf__ uint64_t*>(scratch);
        desc[0] = uint64_t(output); desc[1] = uint64_t(output + Hidden);
        auto dw = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
        for (uint32_t i = 0; i < 41U; ++i) dw[4U + i] = ep[i];
        for (uint32_t i = 45; i < 48U; ++i) dw[i] = 0U;
        s2m3(); store(descriptor, scratch, 192U); m3s();
        for (uint32_t i = 0; i < 8U; ++i) dw[i] = epoch;
        s2m3(); store(plan + Done, scratch, 32U); m3s();
    } else {
        bool ready = false;
        do {
            load(scratch, plan + Done, 32U); m2s();
            auto marker = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
            ready = true;
            for (uint32_t i = 0; i < 8U; ++i) ready = ready && marker[i] == epoch;
        } while (!ready);
    }
    auto sp = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 36864U);
    auto ep = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 40960U);
    load(reinterpret_cast<__ubuf__ uint8_t*>(sp), plan + Prefix + s * 256U, 256U);
    load(reinterpret_cast<__ubuf__ uint8_t*>(ep), plan + Experts, 192U); m2s();
    auto wire = scratch + 45056U;
    auto rowbody = scratch + 50176U;
    for (uint32_t i = 0; i < hits; ++i) {
        const uint32_t slot = list[i * 4U], e = slot / (16U * B);
        auto recv = local + Base + uint64_t(slot) * SlotBytes;
        wait_flags(recv, scratch, WireBlocks, epoch);
        load(wire, recv, WireBytes); m2s();
        const uint32_t row = ep[e] + sp[e] + list[i * 4U + 1U];
        // Unpack wire to the contiguous public body using a single strided DMA.
        s2m3(); store(output + uint64_t(row) * SlotBytes, wire, 480U, WireBlocks, 0U, 32U);
        m3s();
        auto id = reinterpret_cast<__ubuf__ uint32_t*>(rowbody);
        id[0] = r * LocalExperts + e; id[1] = s; id[2] = list[i * 4U + 2U] % B; id[3] = list[i * 4U + 3U];
        for (uint32_t j = 4; j < 8U; ++j) id[j] = 0;
        s2m3(); store(output + uint64_t(row) * SlotBytes + IdentityOffset, rowbody, 32U); m3s();
    }
}
}} // namespace deep_ep::hierarchy
