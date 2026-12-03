// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

#include <kernels/common/ep_packet_receive_layout.h>
#include <deep_ep/layout/ep/token.hpp>

#include <c_api/asc_memory_vector.h>
#include <c_api/asc_simd.h>
#include <c_api/spr/spr.h>
#include <c_api/sys_var/sys_var.h>

namespace PacketReceiveLayout = DispatchDedup::PacketReceiveLayout;

// Vector and packet helpers only. Address arithmetic uses deep_ep::math and
// copies use the asc_* APIs, as in DeepEP-Ascend.
namespace deep_ep {
namespace ub {
__simd_vf__ inline void FillBytes(__ubuf__ uint8_t* dst, uint8_t value, uint32_t bytes)
{
    vector_uint8_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b8(PAT_ALL));
    for (uint32_t offset = 0, remaining = bytes; offset < bytes; offset += 256U)
        asc_storealign(dst + offset, values, asc_update_mask_b8(remaining));
}

__simd_vf__ inline void FillWords(__ubuf__ uint32_t* dst, uint32_t value, uint32_t words)
{
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b32(PAT_ALL));
    for (uint32_t offset = 0, remaining = words; offset < words; offset += 64U)
        asc_storealign(dst + offset, values, asc_update_mask_b32(remaining));
}

__simd_vf__ inline void FillPacketFlags(__ubuf__ uint8_t* packet, uint32_t blocks)
{
    vector_uint32_t ones;
    asc_duplicate_scalar(ones, 0x3f800000U, asc_create_mask_b32(PAT_ALL));
    for (uint32_t block = 0; block < blocks; ++block) {
        uint32_t words = 8U;
        asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(packet + block * 512U + 480U),
                       ones, asc_update_mask_b32(words));
    }
}

// Preserve the original 480B payload blocks and preinitialized 32B wire flags.
__simd_vf__ inline void PackPayload(__ubuf__ uint8_t* wire, __ubuf__ uint8_t* payload,
                                   uint32_t blocks)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    for (uint32_t block = 0; block < blocks; ++block) {
        vector_uint32_t first, last;
        auto* input = reinterpret_cast<__ubuf__ uint32_t*>(payload + block * 480U);
        auto* output = reinterpret_cast<__ubuf__ uint32_t*>(wire + block * 512U);
        asc_loadalign(first, input);
        asc_loadalign(last, input + 64U);
        asc_storealign(output, first, all);
        uint32_t words = 56U;
        asc_storealign(output + 64U, last, asc_update_mask_b32(words));
    }
}

__simd_vf__ inline void SetPacketMarker(__ubuf__ uint8_t* wire, float value)
{
    vector_float marker;
    const auto all = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(marker, value, all);
    uint32_t one = 1U;
    asc_storealign(reinterpret_cast<__ubuf__ float*>(wire + PacketReceiveLayout::kMarkerOffset),
                   marker, asc_update_mask_b32(one));
}

__simd_vf__ inline void FillPrequantPadding(__ubuf__ uint8_t* input,
                                           LlPrequantPadding padding)
{
    vector_uint8_t zeros;
    const auto all = asc_create_mask_b8(PAT_ALL);
    asc_duplicate_scalar(zeros, 0U, all);
    for (uint32_t offset = 0, remaining = padding.inputBytes; offset < padding.inputBytes; offset += 256U)
        asc_storealign(input + padding.inputOffset + offset, zeros, asc_update_mask_b8(remaining));
    if (padding.tailBlockMask) {
        vector_uint32_t wordZeros;
        asc_duplicate_scalar(wordZeros, 0U, asc_create_mask_b32(PAT_ALL));
        // The mask clears a suffix of eight words in this one 32B block.
        vector_int32_t indices = asc_arange(0);
        uint32_t first = 0U;
        while (!(padding.tailBlockMask & (1U << first))) ++first;
        uint32_t words = 8U;
        const auto active = asc_update_mask_b32(words);
        const auto suffix = asc_ge_scalar(indices, int32_t(first), active);
        asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(input + padding.tailBlockOffset), wordZeros, suffix);
    }
    for (uint32_t offset = 0, remaining = padding.tailBytes; offset < padding.tailBytes; offset += 256U)
        asc_storealign(input + padding.tailOffset + offset, zeros, asc_update_mask_b8(remaining));
}

// Compute the same original-route q without FP32 subnormal count arithmetic.
// The caller retains the first-token special case and waits V_S before reading.
__simd_vf__ inline void RoutePrefixCount(__ubuf__ uint32_t* result,
                                        __ubuf__ int32_t* routes,
                                        uint32_t words, int32_t expert)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    vector_uint32_t total;
    asc_duplicate_scalar(total, 0U, all);
    for (uint32_t offset = 0, remaining = words; offset < words; offset += 64U) {
        vector_int32_t ids;
        vector_uint32_t matches, part;
        asc_loadalign(ids, routes + offset);
        const auto active = asc_update_mask_b32(remaining);
        const auto equal = asc_eq_scalar(ids, expert, active);
        asc_duplicate_scalar(matches, 0U, all);
        asc_duplicate_scalar_merge(matches, 1U, equal);
        asc_reduce_sum(part, matches, active);
        asc_add(total, total, part, one);
    }
    asc_storealign(result, total, one);
}

// Each packet has an independent row; never combine flags from different packets.
__simd_vf__ inline void SumPacketFlags(__ubuf__ float* results, __ubuf__ float* flags,
                                      uint32_t rows, uint32_t wordsPerRow)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    for (uint32_t row = 0; row < rows; ++row) {
        vector_float total;
        asc_duplicate_scalar(total, 0.0f, all);
        for (uint32_t offset = 0, remaining = wordsPerRow; offset < wordsPerRow; offset += 64U) {
            vector_float input, part;
            asc_loadalign(input, flags + row * wordsPerRow + offset);
            asc_reduce_sum(part, input, asc_update_mask_b32(remaining));
            asc_add(total, total, part, one);
        }
        // Every output uses a 32B aligned slot; Scalar reads results[row * 8].
        asc_storealign(results + row * 8U, total, one);
    }
}
}  // namespace LlDispatchC

// Count operations use physical UB addresses. Offset zero is a valid address.
namespace count_ub {
template <pipe_t From, pipe_t To>
__aicore__ inline void Sync(event_t id = EVENT_ID0)
{
    asc_sync_notify(From, To, id);
    asc_sync_wait(From, To, id);
}

template <class T>
__aicore__ inline __ubuf__ T* Ub(uint32_t bytes)
{
    return reinterpret_cast<__ubuf__ T*>(uint64_t(bytes));
}

__aicore__ inline void Load(__ubuf__ void* dst, __gm__ void* src,
                            uint32_t bytes, uint32_t bursts = 1U, uint64_t gmGap = 0U)
{
    // align_v2 takes byte pitches between burst starts, including the copied
    // bytes. A zero UB pitch would overwrite the first burst repeatedly.
    const uint32_t ubPitch = (bytes + 31U) / 32U * 32U;
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(dst),
        reinterpret_cast<__gm__ uint8_t*>(src), bursts, bytes, 0U, 0U, false,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes + gmGap, ubPitch);
}

__aicore__ inline void Store(__gm__ void* dst, __ubuf__ void* src,
                             uint32_t bytes, uint32_t bursts = 1U,
                             uint64_t gmGap = 0U, bool uncached = false)
{
    const uint32_t ubPitch = (bytes + 31U) / 32U * 32U;
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(dst),
        reinterpret_cast<__ubuf__ uint8_t*>(src), bursts, bytes,
        uncached ? asc_store_l2_cache_mode::NOTALLOC_CLEAN :
                   asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes + gmGap, ubPitch);
}

__simd_vf__ inline void Fill(__ubuf__ uint32_t* dst, uint32_t value, uint32_t words)
{
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b32(PAT_ALL));
    for (uint32_t i = 0, remaining = words; i < words; i += 64U)
        asc_storealign(dst + i, values, asc_update_mask_b32(remaining));
}

// Write only word zero of each 32B record. Other words remain untouched.
__simd_vf__ inline void RecordReady(__ubuf__ uint32_t* dst, uint32_t value, uint32_t records)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0), sevens;
    asc_duplicate_scalar(sevens, int32_t(7), all);
    asc_and(lane, lane, sevens, all);
    const auto first = asc_eq_scalar(lane, 0, all);
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, all);
    for (uint32_t i = 0, remaining = records * 8U; i < records * 8U; i += 64U)
        asc_storealign(dst + i, values, asc_and(first, asc_update_mask_b32(remaining), all));
}

// Register gather indices are element indices in [0,63]. Only active record
// lanes are stored; a padded 256B source load handles the final eight records.
__simd_vf__ inline void GatherWords(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src,
                                   uint32_t records, int32_t word)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t index = asc_arange(0), sevens;
    asc_duplicate_scalar(sevens, int32_t(7), all);
    asc_and(index, index, sevens, all);
    asc_mul_scalar(index, index, 8, all);
    asc_add_scalar(index, index, word, all);
    for (uint32_t i = 0; i < records; i += 8U) {
        vector_uint32_t input, output;
        asc_loadalign(input, src + i * 8U);
        asc_gather(output, input, (vector_uint32_t&)index);
        uint32_t active = records - i < 8U ? records - i : 8U;
        asc_storealign(dst + i, output, asc_update_mask_b32(active));
    }
}

// Extract two words from each 32B record with one load per eight-record group.
// Smooth count uses this to read C (word 1) and Q (word 2) together instead of
// loading the same record group twice through two single-field calls.
__simd_vf__ inline void GatherWords2(__ubuf__ uint32_t* dstA, __ubuf__ uint32_t* dstB,
                                     __ubuf__ uint32_t* src, uint32_t records,
                                     int32_t wordA, int32_t wordB)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t index = asc_arange(0), sevens;
    asc_duplicate_scalar(sevens, int32_t(7), all);
    asc_and(index, index, sevens, all);
    asc_mul_scalar(index, index, 8, all);
    vector_int32_t indexA, indexB;
    asc_add_scalar(indexA, index, wordA, all);
    asc_add_scalar(indexB, index, wordB, all);
    for (uint32_t i = 0; i < records; i += 8U) {
        vector_uint32_t input, outA, outB;
        asc_loadalign(input, src + i * 8U);
        asc_gather(outA, input, (vector_uint32_t&)indexA);
        asc_gather(outB, input, (vector_uint32_t&)indexB);
        uint32_t active = records - i < 8U ? records - i : 8U;
        const auto mask = asc_update_mask_b32(active);
        asc_storealign(dstA + i, outA, mask);
        asc_storealign(dstB + i, outB, mask);
    }
}

template <bool Floating>
__simd_vf__ inline void Sum(__ubuf__ uint32_t* out, __ubuf__ uint32_t* src, uint32_t words)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    vector_uint32_t total;
    asc_duplicate_scalar(total, 0U, all);
    for (uint32_t i = 0, remaining = words; i < words; i += 64U) {
        vector_uint32_t input, part;
        asc_loadalign(input, src + i);
        const auto mask = asc_update_mask_b32(remaining);
        if constexpr (Floating) {
            asc_reduce_sum((vector_float&)part, (vector_float&)input, mask);
            asc_add((vector_float&)total, (vector_float&)total, (vector_float&)part, one);
        } else {
            asc_reduce_sum(part, input, mask);
            asc_add(total, total, part, one);
        }
    }
    asc_storealign(out, total, one);
}
}

// EP16 BS1 compact count helpers. Each source publishes one 64B route record
// per target rank: two 32B blocks, four expert ids followed by ready=1. They
// only run on the eight logical receive cores and stay in the count UB map.
namespace ub {
constexpr uint32_t kCompactSourceRecords = 16U;
constexpr uint32_t kCompactRecordBytes = 64U;
constexpr uint32_t kCompactReadyWord = 4U;

// Both 32B blocks of all sixteen source records must carry the INT32 ready
// value 1; the FP32 bit pattern belongs to the general count protocol.
__aicore__ inline bool CompactRoutesReady(const __ubuf__ uint32_t* records)
{
    constexpr uint32_t words = kCompactRecordBytes / sizeof(uint32_t);
    for (uint32_t source = 0; source < kCompactSourceRecords; ++source) {
        const uint32_t base = source * words;
        if (records[base + kCompactReadyWord] != 1U ||
            records[base + 8U + kCompactReadyWord] != 1U) return false;
    }
    return true;
}

// Map 16x8 routes to expert-major record ids (localExpert*16 + source). Routes
// outside this rank become UINT32_MAX; duplicate routes are preserved.
__aicore__ inline uint32_t MapCompactRoutes(const __ubuf__ uint32_t* records, uint32_t rank,
                                            uint32_t experts, uint32_t localExperts,
                                            __ubuf__ uint32_t* ids)
{
    constexpr uint32_t words = kCompactRecordBytes / sizeof(uint32_t);
    uint32_t total = 0U;
    for (uint32_t source = 0; source < kCompactSourceRecords; ++source) {
        const uint32_t base = source * words;
        for (uint32_t k = 0; k < 8U; ++k) {
            const uint32_t word = k < 4U ? base + k : base + 8U + (k - 4U);
            const uint32_t expert = records[word];
            uint32_t id = UINT32_MAX;
            if (expert < experts && expert / localExperts == rank)
                id = (expert % localExperts) * kCompactSourceRecords + source;
            ids[total++] = id;
        }
    }
    return total;
}

// Compress each 64-entry half into its own array; counts live at selectedCounts
// word 0 and word 8 so the two groups never overwrite each other.
__aicore__ inline void CompactValidRecords(const __ubuf__ uint32_t* ids, uint32_t total,
                                           __ubuf__ uint32_t* compacted, __ubuf__ uint32_t* selectedCounts)
{
    uint32_t countA = 0U, countB = 0U;
    const uint32_t half = kCompactSourceRecords * 8U / 2U;
    for (uint32_t i = 0; i < total; ++i) {
        const uint32_t id = ids[i];
        if (id == UINT32_MAX) continue;
        if (i < half) compacted[countA++] = id;
        else compacted[64U + countB++] = id;
    }
    selectedCounts[0] = countA;
    selectedCounts[8] = countB;
}

// Inclusive 64-lane integer prefix over one register: log-step gather adds at
// distances 1..32; lanes before the interval start do not join each add.
__simd_vf__ inline void InclusiveScan64(__ubuf__ int32_t* data)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes = asc_arange(0);
    vector_int32_t value, zero;
    asc_loadalign(value, data);
    asc_duplicate_scalar(zero, int32_t(0), all);
    for (uint32_t distance = 1U; distance < 64U; distance <<= 1U) {
        vector_int32_t index, shifted, add;
        asc_add_scalar(index, lanes, -int32_t(distance), all);
        asc_max_scalar(index, index, int32_t(0), all);
        asc_gather((vector_uint32_t&)shifted, (vector_uint32_t&)value, (vector_uint32_t&)index);
        const auto active = asc_ge_scalar(lanes, int32_t(distance), all);
        asc_select(add, shifted, zero, active);
        asc_add(value, value, add, all);
    }
    asc_storealign(data, value, all);
}

// Sparse form: ten independent 64-lane accumulators hold the inclusive prefix
// endpoints 0..63 ... 576..639. Each valid record is broadcast from the
// compacted register and adds one to every lane whose endpoint is >= the id.
// Duplicate ids run the accumulation once per occurrence; no 640-bin histogram
// and no second prefix scan follow.
__simd_vf__ inline void SparsePrefix640(__ubuf__ uint32_t* groupA, uint32_t countA,
                                        __ubuf__ uint32_t* groupB, uint32_t countB,
                                        __ubuf__ int32_t* prefix, uint32_t experts)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes = asc_arange(0), oneVec, zeroVec;
    asc_duplicate_scalar(oneVec, int32_t(1), all);
    asc_duplicate_scalar(zeroVec, int32_t(0), all);
    vector_uint32_t idsA, idsB;
    asc_loadalign(idsA, groupA);
    asc_loadalign(idsB, groupB);
    for (uint32_t group = 0; group < experts / 64U; ++group) {
        vector_int32_t endpoints, accum, cand, index, idMinusOne, inc;
        vector_bool reached;
        asc_add_scalar(endpoints, lanes, int32_t(group * 64U), all);
        asc_duplicate_scalar(accum, int32_t(0), all);
        for (uint32_t i = 0; i < countA; ++i) {
            asc_duplicate_scalar(index, int32_t(i), all);
            asc_gather((vector_uint32_t&)cand, (vector_uint32_t&)idsA, (vector_uint32_t&)index);
            asc_add_scalar(idMinusOne, cand, int32_t(-1), all);
            asc_gt(reached, endpoints, idMinusOne, all);
            asc_select(inc, oneVec, zeroVec, reached);
            asc_add(accum, accum, inc, all);
        }
        for (uint32_t i = 0; i < countB; ++i) {
            asc_duplicate_scalar(index, int32_t(i), all);
            asc_gather((vector_uint32_t&)cand, (vector_uint32_t&)idsB, (vector_uint32_t&)index);
            asc_add_scalar(idMinusOne, cand, int32_t(-1), all);
            asc_gt(reached, endpoints, idMinusOne, all);
            asc_select(inc, oneVec, zeroVec, reached);
            asc_add(accum, accum, inc, all);
        }
        asc_storealign(prefix + group * 64U, accum, all);
    }
}

// One 64-record interval of the dense form. Clamp every mapped id into bins
// 1..64; below-range and invalid ids stay in bin 0 and above-range ids fall in
// the discard bin 65, so only in-interval valid records contribute. `bins`
// receives one full 128-lane uint16 histogram register.
__simd_vf__ inline void CompactIntervalHistogram(__ubuf__ uint16_t* bins, __ubuf__ uint32_t* groupA,
                                                 uint32_t countA, __ubuf__ uint32_t* groupB,
                                                 uint32_t countB, int32_t offset)
{
    const auto all16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t counts;
    asc_duplicate_scalar(counts, static_cast<uint16_t>(0), all16);
    for (uint32_t half = 0; half < 2U; ++half) {
        const uint32_t count = half ? countB : countA;
        __ubuf__ uint32_t* group = half ? groupB : groupA;
        for (uint32_t i = 0; i < count; i += 64U) {
            const uint32_t active = count - i < 64U ? count - i : 64U;
            vector_int32_t ids;
            asc_loadalign((vector_uint32_t&)ids, group + i);
            uint32_t words = active;
            const auto mask32 = asc_update_mask_b32(words);
            uint32_t bytes = active * 4U;
            const auto mask8 = asc_update_mask_b8(bytes);
            asc_max_scalar(ids, ids, offset - 1, mask32);
            asc_min_scalar(ids, ids, offset + 64, mask32);
            asc_add_scalar(ids, ids, 1 - offset, mask32);
            asc_frequency_histogram_bin0(counts, (vector_uint8_t&)ids, mask8);
        }
    }
    asc_storealign(bins, counts, all16);
}

// Dense form: ten 64-record intervals. Each interval builds the hardware
// histogram, widens bins 1..64 into 64 INT32 counts, then runs the vector
// inclusive scan with the previous interval's carry. This never calls the
// sparse form and keeps expert-major/source-minor prefix order.
__aicore__ inline void HistogramPrefix640(__ubuf__ uint32_t* groupA, uint32_t countA,
                                          __ubuf__ uint32_t* groupB, uint32_t countB,
                                          __ubuf__ int32_t* prefix, uint32_t experts,
                                          __ubuf__ uint16_t* bins, __ubuf__ int32_t* scan)
{
    int32_t carry = 0;
    for (uint32_t group = 0; group < experts / 64U; ++group) {
        CompactIntervalHistogram(bins, groupA, countA, groupB, countB, int32_t(group * 64U));
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t lane = 0; lane < 64U; ++lane) scan[lane] = int32_t(bins[lane + 1U]);
        scan[0] += carry;
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        InclusiveScan64(scan);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t lane = 0; lane < 64U; ++lane) prefix[group * 64U + lane] = scan[lane];
        carry = scan[63U];
    }
}

// 40 INT64 per-expert counts from the expert boundaries of the C prefix.
__aicore__ inline void ExpertCounts40(const __ubuf__ int32_t* prefix, __ubuf__ int64_t* counts,
                                      uint32_t localExperts, uint32_t sources)
{
    int64_t base = 0;
    for (uint32_t expert = 0; expert < localExperts; ++expert) {
        const int64_t end = int64_t(prefix[(expert + 1U) * sources - 1U]);
        counts[expert] = end - base;
        base = end;
    }
}
}

}  // namespace deep_ep
