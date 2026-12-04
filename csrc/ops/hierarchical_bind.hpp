// Included inside bind_low_latency; reuses its checked tensor/Session helpers.
module.def("hierarchical_prepare", [](Session& session, py::dict tensors, int b, uintptr_t stream_address) {
    if (session.world() != 16 || (b != 32 && b != 128) || !stream_address || session.combine_only())
        throw std::invalid_argument("Hierarchy experiment requires single-host EP16 and BS32/128");
    const uint64_t base = 256ULL * 1024U * 1024U;
    const uint64_t route_slot = ((b * 32U + 479U) / 480U) * 512U;
    const uint64_t routes = base + uint64_t(40U * 16U * b) * 5120U;
    const uint64_t mirror = routes + 16U * route_slot;
    const uint64_t end = mirror + uint64_t(b) * 5120U + 8960U;
    if (end > session.capacity()) throw std::invalid_argument("Insufficient hierarchy workspace");
    auto* indices = tensor(tensors["indices"], {b, 8}, "int32");
    require_npu(tensors["indices"], "routes");
    auto stream = reinterpret_cast<aclrtStream>(stream_address);
    py::gil_scoped_release release;
    auto* workspace = peer_buffer_base(session, session.rank());
    if (aclrtMemsetAsync(workspace + base, end - base, 0, end - base, stream) != 0)
        throw std::runtime_error("Hierarchy clear failed");
    if (aclrtMemcpyAsync(workspace + routes + uint64_t(session.rank()) * route_slot, b * 32U,
                         indices, b * 32U, ACL_MEMCPY_DEVICE_TO_DEVICE, stream) != 0)
        throw std::runtime_error("Hierarchy route upload failed");
});
module.def("hierarchical_dispatch", [](Session& session, py::dict tensors, int b, bool direct,
                                       uintptr_t stream_address) {
    if (session.world() != 16 || (b != 32 && b != 128) || !stream_address || session.combine_only())
        throw std::invalid_argument("Hierarchy experiment requires single-host EP16 and BS32/128");
    if (deep_ep::jit_num_vec_cores() < 56)
        throw std::invalid_argument("Hierarchy needs 56 vector cores");
    void* input = tensor(tensors["input"], {b, 4096}, "bfloat16");
    void* smooth = tensor(tensors["smooth"], {1, 4096}, "float32");
    void* weights = tensor(tensors["weights"], {b, 8}, "float32");
    void* output = tensor(tensors["output"], {16LL * b * 8, 5120}, "uint8");
    void* descriptor = tensor(tensors["descriptor"], {192}, "uint8");
    for (const char* key : {"input", "smooth", "weights", "output", "descriptor", "comm_args"})
        require_npu(tensors[key], key);
    void* peers = tensor(tensors["comm_args"], {sizeof(deep_ep::comm::CommArgs)}, "uint8")
                  + offsetof(deep_ep::comm::CommArgs, peerMems);
    const int rank = session.rank();
    const uint64_t generation = session.next_generation();
    if (generation > UINT32_MAX) throw std::overflow_error("Hierarchy epoch exhausted");
    const uint32_t epoch = uint32_t(generation);
    const uint32_t direct_arg = direct ? 1U : 0U;
    const std::string source = std::format(R"(
#include <deep_ep/impls/ep/hierarchical.hpp>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void dispatch_server_dedup_kernel(
 __gm__ uint8_t* input, __gm__ uint8_t* smooth, __gm__ uint8_t* weights,
 __gm__ const uint64_t* peers, __gm__ uint8_t* output,
 __gm__ uint8_t* descriptor, uint32_t rank, uint32_t epoch, uint32_t direct) {{
 deep_ep::hierarchy::run<{}>(input, smooth, weights, peers, output, descriptor, rank, epoch, direct != 0U);
}}
static void __instantiate_kernel() {{ auto p = reinterpret_cast<void*>(&dispatch_server_dedup_kernel); (void)p; }}
)", b);
    py::gil_scoped_release release;
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = deep_ep::dispatch_flags();
    const auto kernel = deep_ep::jit->compile("hierarchical", source, options);
    deep_jit::ascend::LaunchOptions launch;
    launch.stream = reinterpret_cast<aclrtStream>(stream_address);
    launch.num_blocks = 56;
    launch.num_ubuf_bytes = deep_ep::jit_num_ubuf_bytes_per_vec_core();
    deep_ep::jit->launch(kernel, launch, input, smooth, weights, peers, output, descriptor, rank, epoch, direct_arg);
});
