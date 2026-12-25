"""Explicit local platform/tool discovery; no remote connections or GPU workload."""

import argparse
import importlib
import json
import os
import shutil
import subprocess

from .knowledge import PLATFORMS


def tool_help(platform, timeout=5):
    result = []
    for command in PLATFORMS[platform]["help"]:
        executable = shutil.which(command[0])
        if executable is None:
            result.append({"tool": command[0], "status": "not_installed"})
            continue
        env = {**os.environ, "PAGER": "cat", "MANPAGER": "cat"}
        try:
            process = subprocess.run(
                [executable, *command[1:]],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                errors="replace",
            )
            result.append(
                {
                    "tool": command[0],
                    "exit_code": process.returncode,
                    "help": (process.stdout + process.stderr)[:16000],
                }
            )
        except subprocess.TimeoutExpired:
            result.append({"tool": command[0], "status": "help_timeout"})
    return result


def capabilities(platform, device=0):
    if platform not in PLATFORMS:
        raise ValueError("Unknown platform.")
    if platform == "cpu":
        props = {"kind": "cpu", "logical_cpus": os.cpu_count()}
    else:
        torch = importlib.import_module("torch")
        plugin, attribute = {
            "ascend": ("torch_npu", "npu"),
            "moore": ("torch_musa", "musa"),
            "cambricon": ("torch_mlu", "mlu"),
        }.get(platform, (None, "cuda"))
        if plugin:
            importlib.import_module(plugin)
        backend = getattr(torch, attribute)
        if not backend.is_available():
            raise ValueError(
                "Selected device backend is unavailable; provide a qualified vendor probe if necessary."
            )
        actual = backend.get_device_properties(device)
        name = str(actual.name).lower()
        if platform == "metax" and not any(
            term in name for term in ["metax", "c500", "c550", "c600", "曦"]
        ):
            raise ValueError(
                "Device identity does not establish a MetaX backend; use a qualified vendor probe."
            )
        if platform == "nvidia" and not any(
            term in name for term in ["nvidia", "tesla", "geforce", "quadro"]
        ):
            raise ValueError("CUDA-compatible API is not proof of an NVIDIA device.")
        if platform == "amd" and (
            not getattr(torch.version, "hip", None) or "hygon" in name
        ):
            raise ValueError("AMD recipe requires actual AMD/ROCm capability evidence.")
        if platform == "hygon" and not any(term in name for term in ["hygon", "dcu"]):
            raise ValueError("Device identity does not establish Hygon/DTK capability.")
        props = {
            "name": str(actual.name),
            "device": device,
            "total_memory_bytes": getattr(actual, "total_memory", None),
            "compute_units": getattr(actual, "multi_processor_count", None),
            "warp_size": getattr(actual, "warp_size", None),
            "shared_memory_per_block": getattr(actual, "shared_memory_per_block", None),
            "instruction_support": "must be queried/qualified, not inferred from CUDA-compatible API",
        }
    return {
        "platform": platform,
        "device_properties": props,
        "tools": tool_help(platform),
        "qualification": "discovery only; requires a nonempty device trace and correctness tests",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=list(PLATFORMS), required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(capabilities(args.platform, args.device)))


if __name__ == "__main__":
    main()
