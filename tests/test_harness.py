import copy
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from edge_harness.analysis import (
    canonical_hash,
    describe_model,
    diagnose,
    summarize_trace,
    validate_contract,
    validate_measurement,
)
from edge_harness.architecture import ROLES, RepositorySet
from edge_harness.knowledge import PLATFORMS
from edge_harness.primitives import Journal, ModelClient
from edge_harness.runner import Harness, run
from edge_harness.trace_io import read_csv_trace, read_nsys_sqlite
from edge_harness.probe import capabilities, tool_help


def contract():
    return {
        "model_revision": "fixture-model",
        "weight_manifest_sha256": canonical_hash("fixture weights"),
        "model_config_sha256": canonical_hash({"model_type": "fixture"}),
        "tokenizer_sha256": canonical_hash("fixture tokenizer"),
        "template_sha256": canonical_hash("fixture template"),
        "dataset_sha256": canonical_hash("fixture tokens"),
        "quantization": {"method": "none"},
        "activation_dtype": "float32",
        "sampling": {"temperature": 0},
        "workloads": [
            {
                "name": "fixture",
                "input_tokens": 4,
                "output_tokens": 2,
                "batch": 1,
                "concurrency": 1,
            }
        ],
        "parallelism": {"tp": 1, "pp": 1},
        "cache_policy": "disabled",
        "graph_policy": "disabled",
        "hardware_id": "synthetic-test-fixture",
    }


def measurement(value=100, memory=100):
    return {
        "contract_hash": validate_contract(contract()),
        "correct": True,
        "profiled": False,
        "measurements": {"latency_ms": [value] * 3, "memory_bytes": [memory] * 3},
    }


def trace():
    return {
        "contract_hash": validate_contract(contract()),
        "traceEvents": [
            {
                "ph": "X",
                "cat": "kernel",
                "name": "fixture_gptq",
                "ts": 0,
                "dur": 10,
                "pid": 1,
                "args": {"device": 0},
            },
            {
                "ph": "X",
                "cat": "kernel",
                "name": "fixture_gptq",
                "ts": 5,
                "dur": 10,
                "pid": 1,
                "args": {"device": 0},
            },
        ],
    }


class MetadataTests(unittest.TestCase):
    def test_qwen_like_w4_hybrid_tuning_focus_comes_from_config(self):
        result = describe_model(
            {
                "text_config": {
                    "model_type": "qwen_like",
                    "num_attention_heads": 8,
                    "num_key_value_heads": 2,
                    "layer_types": ["linear_attention", "full_attention"],
                },
                "quantization_config": {"quant_method": "gptq", "bits": 4},
            }
        )
        focus = " ".join(result["tuning_focus"])
        self.assertIn("packed W4", focus)
        self.assertIn("GQA", focus)
        self.assertIn("recurrent", focus)

    def test_cuda_compatible_api_is_not_metax_identity(self):
        backend = SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda device: SimpleNamespace(
                name="NVIDIA Test Device"
            ),
        )
        fake_torch = SimpleNamespace(cuda=backend)
        with patch(
            "edge_harness.probe.importlib.import_module", return_value=fake_torch
        ):
            with self.assertRaises(ValueError):
                capabilities("metax")

    def test_missing_profiler_is_reported_without_invented_command(self):
        with patch("edge_harness.probe.shutil.which", return_value=None):
            result = tool_help("nvidia")
        self.assertTrue(all(item["status"] == "not_installed" for item in result))

    def test_arbitrary_nested_hybrid_model(self):
        result = describe_model(
            {
                "architectures": ["UnseenForCausalLM"],
                "vision_config": {"x": 1},
                "text_config": {
                    "model_type": "unseen",
                    "hidden_size": 128,
                    "num_experts": 4,
                    "layer_types": ["linear_attention"],
                },
                "quantization_config": {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": 32,
                },
            }
        )
        self.assertEqual(result["dimensions"]["hidden_size"], 128)
        self.assertTrue(result["moe"])
        self.assertEqual(result["multimodal"], ["vision_config"])
        self.assertTrue(any("hybrid" in item for item in result["required_checks"]))

    def test_contract_requires_workload_identity(self):
        value = contract()
        del value["weight_manifest_sha256"]
        with self.assertRaises(ValueError):
            validate_contract(value)

    def test_contract_rejects_placeholder_weight_digest(self):
        value = contract()
        value["weight_manifest_sha256"] = "unknown"
        with self.assertRaises(ValueError):
            validate_contract(value)

    def test_reference_rejects_precision_mismatch(self):
        result = measurement()
        altered = contract()
        altered["activation_dtype"] = "bfloat16"
        with self.assertRaises(ValueError):
            validate_measurement(result, validate_contract(altered))

    def test_profiled_and_incorrect_benchmarks_rejected(self):
        for field, value in [("profiled", True), ("correct", False)]:
            result = measurement()
            result[field] = value
            with self.assertRaises(ValueError):
                validate_measurement(result, validate_contract(contract()))

    def test_requires_repetition_and_finite_values(self):
        for values in [[1, 2], [1, 2, float("nan")], [1, 2, 0]]:
            result = measurement()
            result["measurements"]["latency_ms"] = values
            with self.assertRaises(ValueError):
                validate_measurement(result, validate_contract(contract()))

    def test_kernel_sum_is_not_wall_time(self):
        summary = summarize_trace(trace())
        self.assertEqual(summary["kernel_count"], 2)
        self.assertAlmostEqual(summary["sum_kernel_ms"], 0.02)
        self.assertAlmostEqual(summary["busy_ms_per_process_device"]["1:0"], 0.015)
        self.assertIn("not request latency", summary["warning"])

    def test_multi_rank_clocks_not_combined(self):
        data = trace()
        data["traceEvents"][1]["pid"] = 2
        self.assertEqual(len(summarize_trace(data)["busy_ms_per_process_device"]), 2)

    def test_cpu_only_trace_is_not_gpu_qualification(self):
        with self.assertRaises(ValueError):
            summarize_trace(
                {
                    "traceEvents": [
                        {
                            "ph": "X",
                            "cat": "cpu_op",
                            "name": "aten::add",
                            "ts": 0,
                            "dur": 10,
                        }
                    ]
                }
            )

    def test_cpu_profile_requires_explicit_cpu_target(self):
        result = summarize_trace(
            {
                "traceEvents": [
                    {"ph": "X", "cat": "cpu_op", "name": "fixture", "ts": 0, "dur": 10}
                ]
            },
            target="cpu",
        )
        self.assertEqual(result["event_kind"], "cpu_op")

    def test_native_profiler_recipes_do_not_assume_shared_cli(self):
        self.assertEqual(PLATFORMS["nvidia"]["timeline"], ["nsys"])
        self.assertIn("mcTracer", PLATFORMS["metax"]["timeline"])
        self.assertIsNone(PLATFORMS["metax"]["timeline_prefix"])
        self.assertEqual(PLATFORMS["hygon"]["help"], [])

    def test_hotspot_diagnosis_is_hypothesis(self):
        baseline = {"medians": {"latency_ms": 100}}
        report = diagnose(
            summarize_trace(trace()),
            baseline,
            {"vllm": {"medians": {"latency_ms": 50}}},
        )
        self.assertEqual(report["native_to_reference_ratios"]["vllm"]["latency_ms"], 2)
        self.assertEqual(report["hotspot_hypotheses"][0]["owner_candidate"], "ops")
        self.assertIn("hypothesis", report["hotspot_hypotheses"][0]["status"])

    def test_csv_requires_explicit_schema_and_units(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.csv"
            path.write_text("N,S,E,D,P\nk,1000,4000,0,9\n")
            columns = dict(
                zip(
                    ["name", "start", "end", "device", "process"],
                    ["N", "S", "E", "D", "P"],
                )
            )
            with self.assertRaises(ValueError):
                read_csv_trace(path, columns, None)
            result = read_csv_trace(path, columns, "ns")
            self.assertEqual(result["traceEvents"][0]["dur"], 3)

    def test_nsys_sqlite_export_adapter(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.sqlite"
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE StringIds(id INTEGER,value TEXT)")
            db.execute("INSERT INTO StringIds VALUES(1,'gemm')")
            db.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,demangledName INTEGER,deviceId INTEGER,globalPid INTEGER)"
            )
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1000,6000,1,0,8)")
            db.commit()
            db.close()
            result = read_nsys_sqlite(path)
            self.assertEqual(result["traceEvents"][0]["name"], "gemm")
            self.assertEqual(result["traceEvents"][0]["dur"], 5)


class RepositoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temp.name)
        cls.entries = {}
        for component in ROLES:
            root = cls.base / component
            (root / "src").mkdir(parents=True)
            (root / "role.py").write_text("ROLE = " + repr(ROLES[component]) + "\n")
            (root / "src/value.py").write_text("VALUE = 50\nCORRECT = True\n")
            for args in [
                ["init"],
                ["add", "."],
                [
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.com",
                    "commit",
                    "-m",
                    "Fixture component",
                ],
            ]:
                subprocess.run(
                    ["git", *args], cwd=root, check=True, capture_output=True
                )
            cls.entries[component] = {"path": str(root), "editable_globs": ["src/*"]}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.run_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.run_dir.cleanup)
        self.config = {
            "repositories": copy.deepcopy(self.entries),
            "platform": "metax",
            "experiment": contract(),
            "model_config": {"model_type": "fixture"},
            "metric": "latency_ms",
            "direction": "min",
            "min_improvement": 0.05,
            "guardrails": [
                {"metric": "memory_bytes", "direction": "min", "max_regression": 0}
            ],
        }
        self.journal = Journal(Path(self.run_dir.name) / "output")
        self.harness = Harness(self.config, self.journal)
        self.repos = self.harness.repositories
        self.evidence = {c: self.repos.read(c, "role.py")["evidence"] for c in ROLES}

    def tearDown(self):
        self.repos.settle(False)
        for item in self.entries.values():
            root = Path(item["path"])
            subprocess.run(
                ["git", "reset", "--hard", "HEAD"],
                cwd=root,
                check=True,
                capture_output=True,
            )
            # Only test-created files inside the owned fixture are removed.
            for name in ["src/new.cu", "src/new.py", ".gitmodules"]:
                (root / name).unlink(missing_ok=True)

    def plan(self):
        base_contract = {
            k: "fixture contract"
            for k in ["inputs", "outputs", "dtype_layout", "memory_stream", "errors"]
        }
        return {
            "architecture": [
                {
                    "component": c,
                    "responsibility": ROLES[c],
                    "evidence": [self.evidence[c]],
                }
                for c in ROLES
            ],
            "tasks": [
                {
                    "id": "op",
                    "component": "ops",
                    "kind": "operator",
                    "paths": ["src/value.py"],
                    "depends_on": [],
                    "evidence": [self.evidence["ops"]],
                    "contract": base_contract,
                    "checks": ["oracle"],
                    "provides_ops": ["new_op"],
                },
                {
                    "id": "model",
                    "component": "lm",
                    "kind": "engine",
                    "paths": ["src/value.py"],
                    "depends_on": ["op"],
                    "evidence": [self.evidence["lm"]],
                    "contract": base_contract,
                    "checks": ["full model"],
                    "consumes_new_ops": ["new_op"],
                },
            ],
            "acceptance": {
                "correctness": "fixture oracle",
                "end_to_end": "repeated fixture latency",
            },
        }

    def observations(self):
        evaluator = self.harness.evaluator
        evaluator.observed = {
            "capabilities": {"platform": "metax"},
            "baseline": evaluator.measurement(measurement()),
            "profile": summarize_trace(trace()),
            "reference_vllm": {
                "status": "unsupported",
                "reason": "fixture without GPU",
            },
            "reference_sglang": {
                "status": "unsupported",
                "reason": "fixture without GPU",
            },
        }
        self.harness.baseline = self.harness.best = evaluator.observed["baseline"]

    def test_all_component_mappings_are_required(self):
        entries = copy.deepcopy(self.entries)
        del entries["core"]
        with self.assertRaises(ValueError):
            RepositorySet(entries)

    def test_writes_require_measured_observations_and_plan(self):
        with self.assertRaises(ValueError):
            self.repos.write("lm", "src/value.py", "VALUE=1\n")
        with self.assertRaises(ValueError):
            self.harness.action({"action": "plan", "plan": self.plan()})

    def test_live_core_links_report_pins_and_mounted_components(self):
        root = Path(self.entries["core"]["path"])
        (root / ".gitmodules").write_text(
            '[submodule "submodules/InfiniOps"]\npath = submodules/InfiniOps\nurl = https://github.com/InfiniTensor/InfiniOps.git\n'
        )
        head = self.repos.entries["ops"]["head"]
        with patch(
            "subprocess.check_output",
            return_value="160000 commit " + head + "\tsubmodules/InfiniOps\n",
        ):
            links = self.repos.dependency_links("core")
        self.assertEqual(links[0]["component"], "ops")
        self.assertTrue(links[0]["pin_matches"])

    def test_bringup_requires_a_correct_reference(self):
        self.observations()
        self.harness.evaluator.mode = "bringup"
        self.harness.evaluator.observed["baseline"] = {
            "status": "unsupported",
            "reason": "missing native operator",
        }
        with self.assertRaises(ValueError):
            self.harness.evaluator.ready()

    def test_bringup_accepts_functionality_without_speedup_claim(self):
        self.observations()
        evaluator = self.harness.evaluator
        evaluator.mode = "bringup"
        evaluator.observed["baseline"] = {
            "status": "unsupported",
            "reason": "missing native operator",
        }
        evaluator.observed["profile"] = {
            "status": "unsupported",
            "reason": "native model cannot run",
        }
        evaluator.observed["reference_vllm"] = {
            **evaluator.measurement(measurement()),
            "status": "measured",
        }
        self.harness.baseline = self.harness.best = None
        self.harness.action({"action": "plan", "plan": self.plan()})
        self.harness.action(
            {
                "action": "write",
                "repo": "ops",
                "path": "src/value.py",
                "content": "VALUE=40\nCORRECT=True\n",
            }
        )
        with patch.object(
            evaluator, "evaluate", return_value=evaluator.measurement(measurement(120))
        ):
            result = self.harness.evaluate("Implement missing operator")
        self.assertTrue(result["accepted"])
        self.assertFalse(result["speedup_claim"])
        self.assertEqual(self.harness.accepted_features, 1)
        self.assertEqual(self.harness.accepted_speedups, 0)
        with self.assertRaises(ValueError):
            self.harness.action(
                {
                    "action": "write",
                    "repo": "ops",
                    "path": "src/value.py",
                    "content": "VALUE=10\n",
                }
            )

    def test_optimizer_cannot_disable_native_profile(self):
        self.config["observe"] = {
            "profile": {"status": "unsupported", "reason": "not installed"}
        }
        with self.assertRaises(ValueError):
            self.harness.evaluator.observe("profile")

    def test_service_interruption_revalidates_retained_source(self):
        self.observations()
        self.harness.evaluated = 1

        class FailingClient:
            tokens = 0

            def next(self, messages):
                raise TimeoutError("Synthetic model timeout")

        final = self.harness.evaluator.measurement(measurement())
        with patch.object(
            self.harness.evaluator, "evaluate", return_value=final
        ) as rebuild:
            result = run(self.harness, FailingClient(), "Fixture interruption")
        self.assertEqual(result["interrupted"], "TimeoutError")
        rebuild.assert_called_once()

    def test_forged_read_evidence_rejected(self):
        plan = self.plan()
        plan["architecture"][0]["evidence"] = [
            {"repo": "lm", "path": "role.py", "sha256": "invented"}
        ]
        with self.assertRaises(ValueError):
            self.repos.approve_plan(plan)

    def test_stale_read_evidence_rejected(self):
        (Path(self.entries["ops"]["path"]) / "role.py").write_text("CHANGED = True\n")
        with self.assertRaises(ValueError):
            self.repos.approve_plan(self.plan())

    def test_misplaced_operator_plan_rejected(self):
        plan = self.plan()
        plan["tasks"][0]["component"] = "lm"
        with self.assertRaises(ValueError):
            self.repos.approve_plan(plan)

    def test_missing_stream_contract_rejected(self):
        plan = self.plan()
        del plan["tasks"][0]["contract"]["memory_stream"]
        with self.assertRaises(ValueError):
            self.repos.approve_plan(plan)

    def test_cycle_and_missing_operator_dependency_rejected(self):
        for mutation in ["cycle", "missing"]:
            plan = self.plan()
            if mutation == "cycle":
                plan["tasks"][0]["depends_on"] = ["model"]
            else:
                plan["tasks"][1]["depends_on"] = []
            with self.assertRaises(ValueError):
                self.repos.approve_plan(plan)

    def test_device_kernel_cannot_be_planned_in_lm(self):
        plan = self.plan()
        plan["tasks"][1]["paths"] = ["src/new.cu"]
        with self.assertRaises(ValueError):
            self.repos.approve_plan(plan)

    def test_hidden_device_code_in_lm_cpp_or_python_rejected(self):
        self.repos.approve_plan(self.plan())
        for content in [
            "__global__ void kernel() {}",
            "import triton\n",
            "cudaMalloc(ptr, bytes);",
        ]:
            with self.assertRaises(ValueError):
                self.repos.write("lm", "src/value.py", content)

    def test_operator_device_file_allowed_in_ops(self):
        plan = self.plan()
        plan["tasks"][0]["paths"].append("src/new.cu")
        self.repos.approve_plan(plan)
        self.repos.write("ops", "src/new.cu", "__global__ void kernel() {}")
        self.assertIn("src/new.cu", self.repos.pending()["ops"])

    def test_multi_repository_batch_is_atomic_on_policy_failure(self):
        self.repos.approve_plan(self.plan())
        with self.assertRaises(ValueError):
            self.repos.write_batch(
                [
                    {"repo": "ops", "path": "src/value.py", "content": "VALUE=40\n"},
                    {
                        "repo": "lm",
                        "path": "src/value.py",
                        "content": "__global__ void kernel() {}",
                    },
                ]
            )
        self.assertEqual(self.repos.pending(), {})
        self.assertEqual(
            (Path(self.entries["ops"]["path"]) / "src/value.py").read_text(),
            "VALUE = 50\nCORRECT = True\n",
        )

    def test_rollback_restores_all_components(self):
        self.repos.approve_plan(self.plan())
        changes = [
            {"repo": c, "path": "src/value.py", "content": "VALUE=40\n"}
            for c in ["ops", "lm"]
        ]
        self.repos.write_batch(changes)
        self.assertEqual(set(self.repos.pending()), {"ops", "lm"})
        self.repos.settle(False)
        self.assertFalse(self.repos.changed())

    def test_memory_guardrail_rejects_latency_win(self):
        evaluator = self.harness.evaluator
        accepted, reason = evaluator.improves(
            evaluator.measurement(measurement(80, 120)),
            evaluator.measurement(measurement()),
        )
        self.assertFalse(accepted)
        self.assertEqual(reason["guardrail_violations"], ["memory_bytes"])

    def test_write_must_be_followed_by_evaluation(self):
        self.observations()
        self.harness.action({"action": "plan", "plan": self.plan()})
        self.harness.action(
            {
                "action": "write",
                "repo": "ops",
                "path": "src/value.py",
                "content": "VALUE=40\n",
            }
        )
        with self.assertRaises(ValueError):
            self.harness.action({"action": "read", "repo": "lm", "path": "role.py"})

    def test_whole_loop_multi_repo_fixture_and_final_rebuild(self):
        def tool(repo, code):
            return {"repo": repo, "argv": [sys.executable, "-B", "-c", code]}

        def emit(value):
            return "import json; print(json.dumps(" + repr(value) + "))"

        self.config["observe"] = {
            "capabilities": tool(
                "lm",
                emit(
                    {
                        "platform": "metax",
                        "device_properties": {"name": "synthetic fixture"},
                    }
                ),
            ),
            "baseline": tool("lm", emit(measurement())),
            "profile": tool("lm", emit(trace())),
            "reference_vllm": {
                "status": "unsupported",
                "reason": "synthetic unit test, no device",
            },
            "reference_sglang": {
                "status": "unsupported",
                "reason": "synthetic unit test, no device",
            },
        }
        compile_code = "compile(open('src/value.py').read(), 'src/value.py', 'exec')"
        check_code = "import json,runpy; s=runpy.run_path('src/value.py'); print(json.dumps({'correct':s['CORRECT']}))"
        self.config["build"] = {c: tool(c, compile_code) for c in ["lm", "ops"]}
        self.config["checks"] = {c: tool(c, check_code) for c in ["lm", "ops"]}
        self.config["model_correctness"] = tool("lm", check_code)
        self.config["benchmark"] = tool("lm", emit(measurement(80)))
        self.harness.config.update(self.config)
        actions = [{"action": "observe", "tool": t} for t in self.config["observe"]]
        actions += [
            {"action": "plan", "plan": self.plan()},
            {
                "action": "write_batch",
                "changes": [
                    {
                        "repo": c,
                        "path": "src/value.py",
                        "content": "VALUE=40\nCORRECT=True\n",
                    }
                    for c in ["ops", "lm"]
                ],
            },
            {
                "action": "evaluate",
                "hypothesis": "Synthetic fixture to verify orchestration only.",
            },
            {
                "action": "finish",
                "summary": "Fixture complete; no real model speedup claim.",
            },
        ]

        class FakeClient:
            tokens = 0

            def next(self, messages):
                return json.dumps(actions.pop(0))

        result = run(
            self.harness, FakeClient(), "Synthetic multi-component integration test."
        )
        self.assertEqual(result["accepted_candidates"], 1)
        self.assertEqual(result["evaluated_candidates"], 1)
        self.assertIsNotNone(result["final_revalidation"])
        self.assertEqual(result["final_revalidation"]["medians"]["latency_ms"], 80)

    def test_model_transport_does_not_log_api_key(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read(self):
                return json.dumps(
                    {
                        "usage": {"total_tokens": 8},
                        "choices": [
                            {"message": {"content": '</think>{"action":"state"}'}}
                        ],
                    }
                ).encode()

        previous = os.environ.get("EDGE_AGENT_API_KEY")
        os.environ["EDGE_AGENT_API_KEY"] = "fixture-secret"
        try:
            with patch("urllib.request.urlopen", return_value=Response()) as request:
                client = ModelClient(
                    "https://fixture.invalid/v1", "fixture-model", self.journal
                )
                self.assertEqual(json.loads(client.next([]))["action"], "state")
                self.assertEqual(
                    request.call_args.args[0].get_header("Authorization"),
                    "Bearer fixture-secret",
                )
        finally:
            if previous is None:
                os.environ.pop("EDGE_AGENT_API_KEY", None)
            else:
                os.environ["EDGE_AGENT_API_KEY"] = previous
        self.assertNotIn(
            "fixture-secret", (self.journal.output / "agent.log").read_text()
        )


if __name__ == "__main__":
    unittest.main()
