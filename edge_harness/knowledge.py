"""Executable tuning guidance; recipes are gated by installed capabilities."""

PLATFORMS = {
    "nvidia": {
        "timeline": ["nsys"],
        "counters": ["ncu"],
        "help": [["nsys", "profile", "--help"], ["ncu", "--help"]],
        "timeline_prefix": [
            "nsys",
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--sample=none",
            "-o",
        ],
        "cautions": [
            "Query device tensor-core/dtype and shared-memory limits.",
            "Use a bounded single-kernel counter run; replay perturbs concurrency.",
            "Check counter permission; never change driver/security settings automatically.",
        ],
        "sources": [
            "https://docs.nvidia.com/nsight-systems/UserGuide/",
            "https://docs.nvidia.com/nsight-compute/NsightComputeCli/",
        ],
    },
    "metax": {
        "timeline": ["mcTracer", "torch.profiler"],
        "counters": ["mcProfiler"],
        "help": [],
        "timeline_prefix": None,
        "cautions": [
            "Inspect installed mcTracer CLI/help or use a verified vendor Torch trace adapter.",
            "mcProfiler may require its GUI/remote sampling workflow; no invented CLI.",
            "Verify MACA stream, ABI, visibility mapping and actual kernel dispatch.",
            "Measure warp size, instruction support and memory bandwidth; do not assume CUDA values.",
        ],
        "sources": [
            "https://developer.metax-tech.com/doc?category_ids=61",
            "https://developer.metax-tech.com/api/client/document/preview/994/split_files/mcprofiler.html",
        ],
    },
    "amd": {
        "timeline": ["rocprofv3"],
        "counters": ["rocprof-compute"],
        "help": [["rocprofv3", "--help"]],
        "timeline_prefix": [
            "rocprofv3",
            "--kernel-trace",
            "--hip-trace",
            "--output-format",
            "csv",
            "--",
        ],
        "cautions": [
            "HIP API trace alone is not GPU kernel trace.",
            "Inspect wavefront size, MFMA dtype, LDS/VGPR pressure and actual ISA.",
            "Keep per-rank communication and kernel overlap visible.",
        ],
        "sources": [
            "https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/develop/how-to/using-rocprofv3.html"
        ],
    },
    "hygon": {
        "timeline": ["vendor trace", "torch.profiler"],
        "counters": ["vendor counters"],
        "help": [],
        "timeline_prefix": None,
        "cautions": [
            "Discover DTK-installed profiling tools; AMD CLI availability is not assumed.",
            "Measure wavefront/MFMA support, collective topology and launch process model.",
            "Qualify SDK/library ABI and stream behavior before adopting an AMD recipe.",
        ],
        "sources": [],
    },
    "ascend": {
        "timeline": ["msprof"],
        "counters": ["msprof"],
        "help": [["msprof", "--help"]],
        "timeline_prefix": None,
        "cautions": [
            "Verify installed msprof application invocation from its help.",
            "Separate AI Core compute, DMA, host scheduling and collective time.",
            "Use native tensor formats and tiling limits; do not translate CUDA launches mechanically.",
        ],
        "sources": ["https://github.com/Ascend/msprof"],
    },
    "moore": {
        "timeline": ["vendor trace", "torch.profiler"],
        "counters": ["vendor counters"],
        "help": [],
        "timeline_prefix": None,
        "cautions": [
            "Discover MUSA profiler and supported trace export first.",
            "Verify device subgroup, matrix dtype, alignment and async-copy support.",
        ],
        "sources": [],
    },
    "iluvatar": {
        "timeline": ["vendor trace", "torch.profiler"],
        "counters": ["vendor counters"],
        "help": [],
        "timeline_prefix": None,
        "cautions": [
            "Discover installed CoreX tools and trace categories.",
            "Verify backend instruction/quantization support and library dispatch.",
        ],
        "sources": [],
    },
    "cambricon": {
        "timeline": ["vendor trace", "torch.profiler"],
        "counters": ["vendor counters"],
        "help": [],
        "timeline_prefix": None,
        "cautions": [
            "Discover installed Neuware profiling interface first.",
            "Measure compute/transfer scheduling and native tensor layout constraints.",
        ],
        "sources": [],
    },
    "cpu": {
        "timeline": ["perf", "Python profiler"],
        "counters": ["perf"],
        "help": [["perf", "stat", "--help"]],
        "timeline_prefix": None,
        "cautions": [
            "Measure NUMA, vector ISA, thread oversubscription and memory bandwidth."
        ],
        "sources": [],
    },
}

REFERENCE_METHOD = {
    "vllm": {
        "source": "https://docs.vllm.ai/en/latest/contributing/profiling/",
        "method": "Inspect installed serve/bench help and quantization dispatch; use bounded profiler capture.",
    },
    "sglang": {
        "source": "https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling",
        "method": "Inspect installed benchmark/profile interface; capture prefill and decode separately where needed.",
    },
    "fairness": [
        "Use identical checkpoint bytes, tokenizer/template, token workload and sampling.",
        "Match dtype/quantization, parallelism, cache, graph and concurrency policies.",
        "Benchmark without profiling; collect profile in a separate run.",
        "Report unsupported backends or format repacks explicitly, never change precision silently.",
        "Attribute a gap to dispatch, layout, scheduling, memory or collectives using source evidence.",
        "Record public source revision, path, license and measured mechanism before adaptation.",
        "Integrate the mechanism in the correct Infini component; copying a vendor kernel is not required.",
    ],
}

OPTIMIZATION = {
    "operator": {
        "owner": "ops",
        "diagnosis": [
            "shape-specific kernel cost",
            "memory traffic",
            "packing/dequantization",
            "dispatch fallback",
            "register/shared-memory pressure",
        ],
        "experiments": [
            "split GEMV decode from GEMM prefill",
            "reuse packed weights/workspace",
            "tile/vectorize/fuse only under validated dtype/layout contracts",
        ],
    },
    "scheduling": {
        "owner": "lm",
        "diagnosis": ["CPU launch gaps", "batching", "cache misses", "graph misses"],
        "experiments": [
            "reduce redundant host work",
            "batch/cache policy",
            "graph eligibility without padding semantic changes",
        ],
    },
    "runtime": {
        "owner": "rt",
        "diagnosis": ["allocation churn", "synchronous copies", "cross-stream stalls"],
        "experiments": [
            "pool/reuse lifetime-safe buffers",
            "stream/event dependency fixes",
            "copy overlap",
        ],
    },
    "communication": {
        "owner": "ccl",
        "diagnosis": ["collective critical path", "rank imbalance", "topology"],
        "experiments": [
            "message fusion",
            "communication/compute overlap",
            "qualified topology mapping",
        ],
    },
}

WORKFLOW = [
    "Read live LM/Core/RT/Ops/CCL architecture, public headers and dependency pins.",
    "Inspect model text/multimodal config, quantization metadata and workload/token hashes.",
    "Probe actual device/tool capabilities and run a correct native unprofiled baseline.",
    "Capture a bounded native profile; verify GPU events and separate prefill/decode/load.",
    "Run comparable vLLM/SGLang baselines when supported; record source and dispatch differences.",
    "Rank bottlenecks by critical path and workload frequency, not just cumulative kernel sum.",
    "Submit an evidence-backed module DAG, public contracts and test/rollback plan before editing.",
    "Implement in the owner repository, build dependencies, verify operators and full-model correctness.",
    "Measure unprofiled end-to-end results and memory guardrails, reject/restore invalid or slower changes.",
    "Rebuild and revalidate the retained source; export source identities, provenance and honest limitations.",
]
