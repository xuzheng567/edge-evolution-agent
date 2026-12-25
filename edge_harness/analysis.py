"""Model metadata, trace summarization and comparable experiment contracts."""

from collections import defaultdict
import hashlib
import json
import math
import re


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def describe_model(config):
    text = config.get("text_config", config)
    quant = config.get("quantization_config", text.get("quantization_config", {}))
    layer_types = text.get("layer_types", [])
    architecture = config.get("architectures", text.get("architectures", []))
    result = {
        "config_sha256": canonical_hash(config),
        "architectures": architecture,
        "model_type": text.get("model_type", config.get("model_type", "unknown")),
        "dimensions": {
            k: text.get(k)
            for k in [
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "vocab_size",
            ]
        },
        "quantization": quant,
        "layer_types": layer_types,
        "moe": any(
            text.get(k, 0)
            for k in ["num_experts", "num_local_experts", "n_routed_experts"]
        ),
        "multimodal": [k for k in ["vision_config", "audio_config"] if config.get(k)],
        "required_checks": [
            "tokenizer/template equivalence",
            "prefill/decode separation",
            "all quantized and excluded projection layouts",
            "actual backend dispatch",
        ],
    }
    if quant:
        result["required_checks"] += [
            "bits/group/zero-point/symmetry/act-order",
            "packing and scale dtype, no silent full-weight expansion",
        ]
    if any(
        "linear" in str(x).lower() or "delta" in str(x).lower() for x in layer_types
    ):
        result["required_checks"].append(
            "hybrid attention recurrent state, convolution and attention scheduling"
        )
    if result["moe"]:
        result["required_checks"].append(
            "routing, expert imbalance, expert GEMM and all-to-all"
        )
    if result["multimodal"]:
        result["required_checks"].append(
            "encoder/projector cost and modality-specific correctness"
        )
    result["tuning_focus"] = [
        "Separate model loading, prefill, decode and concurrent serving measurements.",
        "Inspect measured operator shapes/dispatch and cache traffic before choosing a kernel optimization.",
    ]
    if quant.get("bits") == 4:
        result["tuning_focus"] += [
            "Compare packed W4 dispatch, dequantization/scale overhead and weight bandwidth.",
            "Distinguish decode GEMV/small-M from prefill GEMM; verify group/zero-point and excluded layers.",
        ]
    if any(
        "linear" in str(x).lower() or "delta" in str(x).lower() for x in layer_types
    ):
        result["tuning_focus"].append(
            "Profile full attention, chunk/recurrent delta-rule, convolution and recurrent-state updates separately."
        )
    heads, kv_heads = text.get("num_attention_heads"), text.get("num_key_value_heads")
    if isinstance(heads, int) and isinstance(kv_heads, int) and 0 < kv_heads < heads:
        result["tuning_focus"].append(
            "Check GQA head grouping, KV layout and attention backend eligibility."
        )
    if result["moe"]:
        result["tuning_focus"].append(
            "Measure router/expert GEMM, token imbalance and dispatch/combine collectives."
        )
    return result


def interval_union(intervals):
    total, end = 0.0, -math.inf
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize_trace(trace, target="gpu"):
    if target not in {"gpu", "cpu"}:
        raise ValueError("Unknown profile target.")
    events = trace.get("traceEvents", []) if isinstance(trace, dict) else trace
    groups = defaultdict(lambda: {"calls": 0, "sum_us": 0.0})
    intervals = defaultdict(list)
    for event in events:
        category = str(event.get("cat", "")).lower()
        selected = "kernel" in category if target == "gpu" else "cpu_op" in category
        if event.get("ph") != "X" or not selected:
            continue
        duration, start = event.get("dur"), event.get("ts")
        if not isinstance(duration, (int, float)) or not isinstance(
            start, (int, float)
        ):
            continue
        if not math.isfinite(duration) or not math.isfinite(start) or duration <= 0:
            continue
        args = event.get("args") or {}
        device = str(args.get("device", event.get("pid", "unknown")))
        # Distinct rank processes have distinct clocks and must not be unioned.
        timeline = str(event.get("pid", "unknown")) + ":" + device
        name = str(event.get("name", "unknown"))
        groups[name]["calls"] += 1
        groups[name]["sum_us"] += duration
        intervals[timeline].append((start, start + duration))
    if not groups:
        raise ValueError(
            "No positive target compute events; CPU-only/empty traces are not valid GPU evidence."
        )
    cumulative = sum(g["sum_us"] for g in groups.values())
    return {
        "event_kind": "gpu_kernel" if target == "gpu" else "cpu_op",
        "kernel_count": sum(g["calls"] for g in groups.values()),
        "sum_kernel_ms": cumulative / 1000,
        "busy_ms_per_process_device": {
            d: interval_union(v) / 1000 for d, v in intervals.items()
        },
        "hotspots": [
            {"name": n, **v, "share_of_kernel_sum": v["sum_us"] / cumulative}
            for n, v in sorted(groups.items(), key=lambda item: -item[1]["sum_us"])[:30]
        ],
        "warning": "Kernel sum is not request latency, GPU utilization, or multi-rank critical-path time."
        if target == "gpu"
        else "CPU operator sum is not request wall time or CPU utilization.",
    }


def diagnose(profile, baseline, references):
    hypotheses = []
    for hotspot in profile["hotspots"][:10]:
        name = hotspot["name"].lower()
        if any(
            term in name
            for term in ["allreduce", "all_reduce", "alltoall", "nccl", "rccl"]
        ):
            owner, check = (
                "ccl",
                "collective algorithm, rank imbalance, topology and overlap",
            )
        elif any(term in name for term in ["memcpy", "memset", "malloc"]):
            owner, check = (
                "rt",
                "buffer reuse, copy direction, stream dependencies and allocation lifetime",
            )
        else:
            owner, check = (
                "ops",
                "shape, dispatch, dtype/layout, bandwidth and instruction utilization",
            )
        hypotheses.append(
            {
                "kernel": hotspot["name"],
                "owner_candidate": owner,
                "evidence": {
                    k: hotspot[k] for k in ["calls", "sum_us", "share_of_kernel_sum"]
                },
                "investigate": check,
                "status": "hypothesis; source and counter evidence required",
            }
        )
    gaps = {}
    for engine, result in references.items():
        if result.get("status") == "unsupported":
            gaps[engine] = result
            continue
        gaps[engine] = {
            metric: baseline["medians"][metric] / value
            for metric, value in result["medians"].items()
            if metric in baseline["medians"]
        }
    return {
        "hotspot_hypotheses": hypotheses,
        "native_to_reference_ratios": gaps,
        "additional_probes": [
            "CPU launch gaps and request timeline",
            "prefill vs decode annotations",
            "memory traffic and occupancy counters",
            "actual kernel dispatch and shapes",
        ],
        "warning": "Ratios have metric-specific direction. Kernel share is not an end-to-end speedup prediction.",
    }


CONTRACT_FIELDS = {
    "model_revision",
    "weight_manifest_sha256",
    "tokenizer_sha256",
    "template_sha256",
    "dataset_sha256",
    "quantization",
    "activation_dtype",
    "sampling",
    "workloads",
    "parallelism",
    "cache_policy",
    "graph_policy",
    "hardware_id",
    "model_config_sha256",
}


def validate_contract(contract):
    if not CONTRACT_FIELDS.issubset(contract):
        raise ValueError(
            "Experiment contract misses model/precision/workload/topology identity fields."
        )
    if any(contract[k] is None or contract[k] == "" for k in CONTRACT_FIELDS):
        raise ValueError("Experiment identity fields cannot be empty or unknown.")
    for key in [
        "weight_manifest_sha256",
        "model_config_sha256",
        "tokenizer_sha256",
        "template_sha256",
        "dataset_sha256",
    ]:
        if not isinstance(contract[key], str) or not re.fullmatch(
            r"[a-fA-F0-9]{64}", contract[key]
        ):
            raise ValueError(
                "Experiment identity requires a complete SHA256 digest: " + key
            )
    if not contract["workloads"] or not isinstance(contract["workloads"], list):
        raise ValueError("Provide at least one explicit prefill/decode/load workload.")
    names = []
    for workload in contract["workloads"]:
        if not all(
            k in workload
            for k in ["name", "input_tokens", "output_tokens", "batch", "concurrency"]
        ):
            raise ValueError("Workloads require lengths, batch and concurrency.")
        if any(
            type(workload[k]) is not int or workload[k] < 1
            for k in ["input_tokens", "output_tokens", "batch", "concurrency"]
        ):
            raise ValueError("Workload sizes must be positive integers.")
        names.append(workload["name"])
    if len(set(names)) != len(names):
        raise ValueError("Workload names must be unique.")
    return canonical_hash(contract)


def validate_measurement(result, contract_hash, min_samples=3):
    if result.get("contract_hash") != contract_hash:
        raise ValueError(
            "Framework/model/precision/workload contract mismatch; comparison is invalid."
        )
    if result.get("profiled") is not False or result.get("correct") is not True:
        raise ValueError(
            "Performance requires verified correctness and profiling disabled."
        )
    measurements = result.get("measurements", {})
    if not measurements:
        raise ValueError("No benchmark measurements.")
    for name, values in measurements.items():
        if not isinstance(values, list) or len(values) < min_samples:
            raise ValueError("Insufficient repeated measurements: " + name)
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0
            for v in values
        ):
            raise ValueError("Performance measurements must be positive and finite.")
    return measurements
