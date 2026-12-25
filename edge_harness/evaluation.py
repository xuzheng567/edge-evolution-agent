"""Fixed external tools and multi-component evaluation, outside Agent edit scope."""

import json
import math
import os
import signal
import statistics
import subprocess
import time
from pathlib import Path

from .analysis import summarize_trace, validate_contract, validate_measurement
from .trace_io import read_trace


class Evaluation:
    def __init__(self, repositories, config, journal):
        self.repositories, self.config, self.journal = repositories, config, journal
        self.contract_hash = validate_contract(config["experiment"])
        self.observed = {}
        self.sequence = 0
        self.mode = config.get("mode", "optimize")
        if self.mode not in {"bringup", "optimize"}:
            raise ValueError("Mode must be bringup or optimize.")
        if config.get("direction", "min") not in {"min", "max"}:
            raise ValueError("Metric direction must be min or max.")
        improvement = config.get("min_improvement", 0.05)
        if (
            type(improvement) not in (int, float)
            or not math.isfinite(improvement)
            or not 0 < improvement < 1
        ):
            raise ValueError(
                "Minimum improvement must be finite and between zero and one."
            )
        if (
            type(config.get("min_samples", 3)) is not int
            or config.get("min_samples", 3) < 3
        ):
            raise ValueError(
                "At least three unprofiled benchmark samples are required."
            )

    def command(self, name, spec, structured=True):
        argv = spec["argv"]
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(a, str) for a in argv)
        ):
            raise ValueError(
                "Fixed tools require nonempty argv arrays, never a model-generated shell command."
            )
        cwd = self.repositories.workspace(spec["repo"]).root
        self.sequence += 1
        target = self.journal.output / f"{self.sequence:04d}-{name}.log"
        environment = os.environ.copy()
        environment.update(spec.get("env", {}))
        environment["EDGE_HARNESS_OUTPUT_DIR"] = str(self.journal.output)
        environment["EDGE_HARNESS_CONTRACT_HASH"] = self.contract_hash
        start = time.monotonic()
        with target.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(
                argv,
                cwd=cwd,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name != "nt"),
            )
            try:
                code = process.wait(timeout=spec.get("timeout_seconds", 300))
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        capture_output=True,
                    )
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                code = 124
        self.journal.emit(
            "command",
            tool=name,
            exit_code=code,
            log=target.name,
            elapsed_seconds=time.monotonic() - start,
        )
        text = target.read_text(encoding="utf-8", errors="replace")
        if code:
            raise RuntimeError(f"{name} failed ({code}): {text[-8000:]}")
        if not structured:
            return {"completed": True}
        result = json.loads(text.strip().splitlines()[-1])
        if not isinstance(result, dict):
            raise ValueError("Fixed tool result must be a JSON object.")
        return result

    def measurement(self, result):
        values = validate_measurement(
            result, self.contract_hash, self.config.get("min_samples", 3)
        )
        if self.config["metric"] not in values:
            raise ValueError("Required objective metric is missing.")
        return {
            "measurements": values,
            "medians": {k: statistics.median(v) for k, v in values.items()},
            "contract_hash": self.contract_hash,
        }

    def observe(self, name):
        if self.repositories.pending():
            raise ValueError(
                "Observation tools only run on the retained baseline, without pending edits."
            )
        if name not in {
            "capabilities",
            "baseline",
            "profile",
            "reference_vllm",
            "reference_sglang",
        }:
            raise ValueError("Unknown observation tool.")
        if name in self.observed:
            return self.observed[name]
        specs = self.config.get("observe", {})
        if name not in specs:
            if name.startswith("reference_"):
                raise ValueError(
                    "Configure an explicit unsupported reason or a fixed reference collector."
                )
            raise ValueError("Required observation collector is missing: " + name)
        spec = specs[name]
        if spec.get("status") == "unsupported":
            allowed = name.startswith("reference_") or (
                self.mode == "bringup" and name in {"baseline", "profile"}
            )
            if not allowed or len(spec.get("reason", "")) < 8:
                raise ValueError(
                    "Unavailable tools require a reason and a mode that permits missing native support."
                )
            result = {"status": "unsupported", "reason": spec["reason"]}
        else:
            result = self.command(name, spec)
            if name == "capabilities":
                if result.get("platform") != self.config["platform"] or not result.get(
                    "device_properties"
                ):
                    raise ValueError(
                        "Capabilities must identify the selected platform and actual device properties."
                    )
            elif name == "profile":
                if result.get("contract_hash") != self.contract_hash:
                    raise ValueError(
                        "Profile was not collected under the frozen model/workload contract."
                    )
                if "trace_file" in result:
                    trace_path = Path(result["trace_file"]).resolve(strict=True)
                    if not trace_path.is_relative_to(self.journal.output):
                        raise ValueError(
                            "Profile artifacts must be in the external run output directory."
                        )
                    trace = read_trace(
                        trace_path,
                        result.get("format", "chrome"),
                        result.get("columns"),
                        result.get("time_unit"),
                    )
                else:
                    trace = result
                result = summarize_trace(
                    trace, target="cpu" if self.config["platform"] == "cpu" else "gpu"
                )
            else:
                details = result.get("implementation", {})
                result = self.measurement(result)
                if details:
                    result["implementation"] = details
                result["status"] = "measured"
        self.observed[name] = result
        self.journal.emit("observation", tool=name, result=result)
        return result

    def ready(self):
        required = {
            "capabilities",
            "baseline",
            "profile",
            "reference_vllm",
            "reference_sglang",
        }
        if not required.issubset(self.observed):
            raise ValueError(
                "Collect capabilities, native baseline/profile and both reference statuses before planning."
            )
        if (
            self.mode == "bringup"
            and self.observed["baseline"].get("status") == "unsupported"
        ):
            references = [
                self.observed[n] for n in ["reference_vllm", "reference_sglang"]
            ]
            if not any(item.get("status") == "measured" for item in references):
                raise ValueError(
                    "Bring-up without native support requires a correct same-contract reference."
                )

    def evaluate(self):
        self.ready()
        if not self.repositories.plan:
            raise ValueError("A module plan is required.")
        tasks = {t["id"]: t for t in self.repositories.plan["tasks"]}
        built = set()
        for task_id in self.repositories.order:
            component = tasks[task_id]["component"]
            if component in built:
                continue
            if component not in self.config.get(
                "build", {}
            ) or component not in self.config.get("checks", {}):
                raise ValueError(
                    "Every planned component needs fixed build and correctness tools."
                )
            self.command(
                "build-" + component, self.config["build"][component], structured=False
            )
            result = self.command(
                "check-" + component, self.config["checks"][component]
            )
            if result.get("correct") is not True:
                raise ValueError("Component correctness failed: " + component)
            built.add(component)
        correct = self.command("model-correctness", self.config["model_correctness"])
        if correct.get("correct") is not True:
            raise ValueError("Full-model correctness failed.")
        result = self.measurement(self.command("benchmark", self.config["benchmark"]))
        return result

    def improves(self, candidate, best):
        name = self.config["metric"]
        ratio = candidate["medians"][name] / best["medians"][name]
        threshold = self.config.get("min_improvement", 0.05)
        improved = (
            ratio <= 1 - threshold
            if self.config.get("direction", "min") == "min"
            else ratio >= 1 + threshold
        )
        violations = []
        for guard in self.config.get("guardrails", []):
            key = guard["metric"]
            if key not in candidate["medians"] or key not in best["medians"]:
                raise ValueError("Required guardrail metric is missing.")
            ratio_guard = candidate["medians"][key] / best["medians"][key]
            limit = guard.get("max_regression", 0)
            direction = guard.get("direction", "min")
            if direction not in {"min", "max"} or not 0 <= limit < 1:
                raise ValueError("Invalid metric guardrail.")
            if (direction == "min" and ratio_guard > 1 + limit) or (
                direction == "max" and ratio_guard < 1 - limit
            ):
                violations.append(key)
        return improved and not violations, {
            "objective_ratio": ratio,
            "guardrail_violations": violations,
        }
