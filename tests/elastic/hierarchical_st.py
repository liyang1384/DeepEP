"""Experimental branch called only by test_ep_low_latency.py --hierarchical."""
import hashlib
import json
import os
from pathlib import Path


def entries(routes, rank):
    return sorted((g, s, t, k) for s, tokens in enumerate(routes)
                  for t, row in enumerate(tokens) for k, g in enumerate(row)
                  if 0 <= g < 640 and g // 40 == rank)


def run_case(buffer, args, rank, world, m, mode, st):
    import torch
    from deep_ep._native import require_native
    from deep_ep._runtime import runtime_of

    if (world, args.hidden, args.num_topk, args.num_experts, args.dtype, args.smooth) != (
            16, 4096, 8, 640, "bf16", "shared"):
        raise ValueError("Hierarchy requires EP16/H4096/K8/E640/BF16/shared smooth")
    if m != 256 or args.skip_check:
        raise ValueError("Hierarchy requires capacity256 and correctness checks")
    if not args.dispatch_only or args.clock_align_mode != "stream":
        raise ValueError("Hierarchy experiment requires dispatch-only and stream clock alignment")
    native, runtime = require_native("hierarchical experiment"), runtime_of(buffer)
    if runtime.low_latency_comm_args is None:
        runtime.low_latency_comm_args = buffer._upload_low_latency(
            native.low_latency_comm_args(runtime.native), torch.device(f"npu:{rank}"))
    b = args.num_tokens
    cpu_x = st["payload"]([rank] * b, range(b), 4096, torch.bfloat16)
    cpu_smooth = st["smooth_table"](640, 4096, "shared")
    weights = (torch.arange(1, 9, dtype=torch.float32) / 32).repeat(b, 1)
    tensors = dict(input=cpu_x.npu(), smooth=cpu_smooth.npu(), weights=weights.npu(),
                   output=torch.empty((16 * b * 8, 5120), dtype=torch.uint8, device="npu"),
                   descriptor=torch.empty(192, dtype=torch.uint8, device="npu"),
                   comm_args=runtime.low_latency_comm_args)
    untimed_warmups = [0]

    def progress(phase):
        st["record_case_progress"](args, rank, m, mode, phase)

    def prepare(routes):
        tensors["indices"] = torch.tensor(routes[rank], dtype=torch.int32, device="npu")
        torch.npu.synchronize()
        with torch.npu.stream(runtime.stream):
            native.hierarchical_prepare(runtime.native, tensors, b, runtime.stream.npu_stream)
        st["completion_boundary"](args)

    def invoke():
        with torch.npu.stream(runtime.stream):
            native.hierarchical_dispatch(runtime.native, tensors, b, args.hierarchical == "direct",
                                         runtime.stream.npu_stream)
        if untimed_warmups[0]:
            st["completion_boundary"](args)
            untimed_warmups[0] -= 1
        return tensors

    def baseline_reference(routes):
        """Run the actual LL shared-Smooth path outside performance sampling."""
        st["completion_boundary"](args)
        indices = torch.tensor(routes[rank], dtype=torch.int64, device="npu")
        recv, public_idx, public_weights, handle, event = buffer.dispatch(
            tensors["input"], topk_idx=indices, topk_weights=tensors["weights"],
            num_experts=640, num_max_tokens_per_rank=m, do_expand=True,
            do_cpu_sync=False, do_handle_copy=bool(args.do_handle_copy),
            smooth=tensors["smooth"])
        event.current_stream_wait()
        st["completion_boundary"](args)
        expected = entries(routes, rank)
        count = len(expected)

        def extract():
            if not handle.is_low_latency or public_idx is not None or public_weights is not None:
                raise AssertionError("Reference did not use LL shared-Smooth dispatch")
            if int(handle.send_counts[-1].item()) != count:
                raise AssertionError("Reference row count differs")
            metadata = handle.destination_index[:count].cpu().tolist()
            identities = [(routes[s][t][k], s, t, k) for s, t, k in metadata]
            order = sorted(range(count), key=lambda i: identities[i])
            if [identities[i] for i in order] != expected:
                raise AssertionError("Reference route metadata differs")
            reference[0] = (recv[0][:count].cpu()[order].contiguous(),
                            recv[1][:count].cpu()[order].contiguous())

        reference = [None]
        st["agree_check"](extract, args, rank)
        return reference[0]

    def check(routes, baseline, zero=False):
        expected = entries(routes, rank)
        descriptor = tensors["descriptor"].cpu().view(torch.int32).tolist()
        counts = [0] * 40
        for g, _, _, _ in expected:
            counts[g % 40] += 1
        prefix = [0]
        for value in counts:
            prefix.append(prefix[-1] + value)
        if descriptor[4:45] != prefix or descriptor[45:48] != [0, 0, 0]:
            raise AssertionError(f"Hierarchy prefix differs: {descriptor[4:45]} vs {prefix}")
        actual = tensors["output"][:len(expected)].cpu()
        identities = actual[:, 4160:4176].contiguous().view(torch.int32).tolist()
        if identities != [list(item) for item in expected]:
            raise AssertionError(f"Hierarchy row identities differ: {identities[:8]} vs {expected[:8]}")
        if expected:
            sources, tokens = zip(*[(s, t) for _, s, t, _ in expected])
            values = st["payload"](sources, tokens, 4096, torch.bfloat16)
            if zero:
                values.zero_()
            refx, refs = st["smooth_reference"](values, cpu_smooth)
            actual_q = actual[:, :4096].contiguous().view(torch.int8)
            actual_s = actual[:, 4096:4100].contiguous().view(torch.int32)
            if not torch.equal(actual_q, baseline[0]) or not torch.equal(actual_q, refx):
                raise AssertionError("Hierarchy INT8 differs from actual LL baseline or CPU reference")
            if not torch.equal(actual_s, baseline[1].view(torch.int32)):
                raise AssertionError("Hierarchy scale bit patterns differ from actual LL baseline")
            torch.testing.assert_close(actual_s.view(torch.float32), refs, rtol=1e-6, atol=1e-8)
            if not torch.equal(actual[:, 4128:4160], weights[0].view(torch.uint8).expand(len(expected), 32)):
                raise AssertionError("Hierarchy full TopK weights differ")
            if torch.any(actual[:, 4100:4128] != 0):
                raise AssertionError("Hierarchy input padding differs")
        return len(expected)

    progress("hierarchy.prepare")
    mapped = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
              if len(line.split()) >= 6}
    classes = [
        [p for p in mapped if "/deep_ep/_C." in p and p.endswith(".so")],
        [p for p in mapped if p.endswith("/libdeepep_kernels.so")],
        [p for p in mapped if p.endswith("/libshmem.so")],
        [p for p in mapped if p.endswith("/aclshmem_bootstrap_config_store.so")],
    ]
    if not all(len(paths) == 1 for paths in classes):
        raise AssertionError(f"Cannot audit native/SDK mappings: {classes}")
    libraries = {paths[0]: hashlib.sha256(Path(paths[0]).read_bytes()).hexdigest() for paths in classes}
    Path(args.run_directory, f"loaded_rank_{rank:03d}.json").write_text(
        json.dumps(dict(pid=os.getpid(), session=os.getsid(0), rank=rank, libraries=libraries)))
    probes = []
    normal = st["make_routes"](16, b, 8, 640, args.seed, mode)
    probes.append(("declared", normal))
    probes.append(("changed_seed", st["make_routes"](16, b, 8, 640, args.seed + 1, mode)))
    probes.append(("duplicate_invalid", [[[row[0], row[0], -1, row[3], row[4], -1, row[6], row[7]]
                                        for row in rows] for rows in normal]))
    probes.append(("hotspot", st["make_routes"](16, b, 8, 640, args.seed, "hotspot")))
    probes.append(("all_empty", [[[-1] * 8 for _ in range(b)] for _ in range(16)]))
    probes.append(("zero_payload", normal))
    checked = []
    for label, routes in probes:
        progress(f"hierarchy.check.{label}")
        if label == "zero_payload":
            tensors["input"].zero_()
        baseline = baseline_reference(routes)
        prepare(routes)
        # Consecutive epochs reuse all slots, including same-token duplicates.
        for _ in range(3):
            invoke()
            st["completion_boundary"](args)
        count = [None]
        st["agree_check"](lambda: count.__setitem__(0, check(routes, baseline, label == "zero_payload")), args, rank)
        checked.append(dict(probe=label, rows=count[0], repeated_epochs=3,
                            int8="bitwise LL baseline", scale="bitwise LL baseline"))
    tensors["input"].copy_(cpu_x.npu())
    baseline = baseline_reference(normal)
    prepare(normal)
    invoke()
    st["completion_boundary"](args)
    st["agree_check"](lambda: check(normal, baseline), args, rank)
    args.sample_route_sha256 = hashlib.sha256(json.dumps(normal, separators=(",", ":")).encode()).hexdigest()
    untimed_warmups[0] = args.warmup
    perf = st["sample_operation"](buffer, invoke, lambda _: check(normal, baseline), args, "dispatch", rank, m, mode, progress)
    st["completion_boundary"](args)
    st["agree_check"](lambda: check(normal, baseline), args, rank)
    result = dict(case_id=args.case_id, route=mode, correctness="passed", backend="hierarchical-" + args.hierarchical,
                  config=st["case_config"](args, m), tested_operations=["dispatch"],
                  correctness_probes=checked, shape_contract="EP16-H4096-E640-sharedSmooth-scale4-weights32-stride5120",
                  implementation="scalar route predicates + vector stable compression; 24 TX/32 RX")
    if perf is not None:
        result["dispatch"] = perf
    Path(args.run_directory, f"hierarchical_rank_{rank:03d}_case_{args.case_id:05d}.json").write_text(
        json.dumps(result, indent=2))
    if rank == 0:
        print(json.dumps(result), flush=True)
    progress("complete")
    return result
