"""Component ownership, live repository evidence and checked development plans."""

import fnmatch
import configparser
import hashlib
import re
import subprocess
from pathlib import Path, PurePosixPath

from .primitives import Workspace

ROLES = {
    "lm": "InfiniLM: model loading, graph/scheduling, cache policy, public operator calls",
    "core": "InfiniCore: inspect actual facade, component aggregation and dependency pins",
    "rt": "InfiniRT: devices, memory allocation/copies, streams/events and runtime lifetime",
    "ops": "InfiniOps: operator API/descriptors, numerical compute, device kernels and backend dispatch",
    "ccl": "InfiniCCL: collectives, communicators and communication topology",
}
KINDS = {
    "engine": "lm",
    "integration": "core",
    "runtime": "rt",
    "operator": "ops",
    "communication": "ccl",
}
DEVICE_CODE = re.compile(
    r"__global__|__device__|<<<|@(?:triton\.)?jit|\bimport\s+triton\b|\b(?:dlopen|dlsym)\s*\(|"
    r"\b(?:cuda|hip|mc)(?:Malloc|Free|Memcpy|LaunchKernel)\s*\("
)
DEVICE_SUFFIXES = {".cu", ".cuh", ".maca", ".hip", ".cl"}


def digest(content):
    return hashlib.sha256(content).hexdigest()


class RepositorySet:
    def __init__(self, entries):
        if not set(ROLES).issubset(entries):
            raise ValueError(
                "Map lm, core, rt, ops and ccl explicitly; missing components are not inferred."
            )
        self.entries = entries
        self.workspaces = {}
        self.receipts = {}
        self.plan = None
        roots = []
        for name, item in entries.items():
            root = Path(item["path"]).resolve(strict=True)
            if root in roots:
                raise ValueError("Components must have distinct Git roots.")
            roots.append(root)
            workspace = Workspace(root, item.get("editable_globs", []))
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            if item.get("expected_commit") and head != item["expected_commit"]:
                raise ValueError(
                    "Repository revision differs from the configured baseline: " + name
                )
            item["head"] = head
            self.workspaces[name] = workspace

    def workspace(self, name):
        if name not in self.workspaces:
            raise ValueError("Unknown repository component.")
        return self.workspaces[name]

    def read(self, component, path, offset=0, limit=16000):
        if (
            type(offset) is not int
            or offset < 0
            or type(limit) is not int
            or not 1 <= limit <= 32000
        ):
            raise ValueError("Invalid read window.")
        file = self.workspace(component).path(path)
        content = file.read_bytes()
        text = content.decode("utf-8")
        receipt = {"repo": component, "path": path, "sha256": digest(content)}
        self.receipts[(component, path)] = receipt
        return {
            "text": text[offset : offset + limit],
            "evidence": receipt,
            "total_chars": len(text),
        }

    def listing(self, component, path="."):
        workspace = self.workspace(component)
        root = workspace.path(path)
        return sorted(
            p.relative_to(workspace.root).as_posix()
            for p in root.iterdir()
            if p.name != ".git"
        )[:100]

    def snapshot(self):
        return {
            name: {
                "head": self.entries[name]["head"],
                "role": ROLES.get(name, "Read-only reference implementation"),
                "editable_globs": self.entries[name].get("editable_globs", []),
                "dependency_links": self.dependency_links(name),
            }
            for name in self.entries
        }

    def dependency_links(self, component):
        root = self.workspace(component).root
        modules = root / ".gitmodules"
        if not modules.is_file():
            return []
        parser = configparser.ConfigParser(interpolation=None)
        parser.read_string(modules.read_text(encoding="utf-8"))
        links = []
        canonical = {
            "infinilm": "lm",
            "infinicore": "core",
            "infinirt": "rt",
            "infiniops": "ops",
            "infiniccl": "ccl",
        }
        for section in parser.sections():
            item = parser[section]
            path, url = item.get("path", ""), item.get("url", "")
            if not path:
                continue
            self.workspace(component).path(path)
            slug = url.rstrip("/").split("/")[-1].removesuffix(".git").lower()
            target = canonical.get(slug)
            record = subprocess.check_output(
                ["git", "ls-tree", "HEAD", "--", path], cwd=root, text=True
            ).split()
            pinned = record[2] if record and record[0] == "160000" else None
            mounted = self.entries.get(target, {}).get("head")
            links.append(
                {
                    "path": path,
                    "component": target,
                    "pinned_commit": pinned,
                    "mounted_commit": mounted,
                    "pin_matches": pinned == mounted if pinned and mounted else None,
                }
            )
        return links

    def evidence(self, receipt):
        key = (receipt.get("repo"), receipt.get("path"))
        if key not in self.receipts or receipt != self.receipts[key]:
            raise ValueError("Plan evidence must reference a successful read receipt.")
        current = self.workspace(key[0]).path(key[1]).read_bytes()
        if digest(current) != receipt["sha256"]:
            raise ValueError("Plan evidence became stale; read and plan again.")

    def approve_plan(self, plan):
        if self.pending():
            raise ValueError(
                "Evaluate or discard pending edits before replacing a plan."
            )
        architecture = plan.get("architecture", [])
        if len(architecture) != len(ROLES) or {
            a.get("component") for a in architecture
        } != set(ROLES):
            raise ValueError(
                "Explain all five component roles using live repository evidence."
            )
        for description in architecture:
            if len(
                description.get("responsibility", "").strip()
            ) < 12 or not description.get("evidence"):
                raise ValueError(
                    "Each component requires a responsibility and read evidence."
                )
            for receipt in description["evidence"]:
                if receipt.get("repo") != description["component"]:
                    raise ValueError("A component role must cite its own repository.")
                self.evidence(receipt)
        tasks = plan.get("tasks", [])
        if not tasks or len({t.get("id") for t in tasks}) != len(tasks):
            raise ValueError("Provide uniquely named module tasks.")
        known = {t["id"]: t for t in tasks}
        for task in tasks:
            component = task.get("component")
            if KINDS.get(task.get("kind")) != component:
                raise ValueError(
                    "Module responsibility conflicts with component ownership."
                )
            if not task.get("paths") or not task.get("checks"):
                raise ValueError(
                    "Each module needs concrete paths and verification checks."
                )
            contract = task.get("contract", {})
            if any(
                not isinstance(contract.get(k), str) or not contract[k].strip()
                for k in [
                    "inputs",
                    "outputs",
                    "dtype_layout",
                    "memory_stream",
                    "errors",
                ]
            ):
                raise ValueError(
                    "Specify API, shape/dtype/layout, ownership/stream and error contracts."
                )
            if not task.get("evidence"):
                raise ValueError(
                    "Each task needs evidence for its implementation location."
                )
            for receipt in task["evidence"]:
                self.evidence(receipt)
            for path in task["paths"]:
                self.validate_path(component, path)
            dependencies = task.get("depends_on", [])
            if not isinstance(dependencies, list) or len(set(dependencies)) != len(
                dependencies
            ):
                raise ValueError("Dependencies must be a unique task-id list.")
            if any(d not in known or d == task["id"] for d in dependencies):
                raise ValueError("Unknown or self-referential dependency.")
        order, active = [], set()

        def visit(name):
            if name in active:
                raise ValueError("Module dependency graph contains a cycle.")
            if name in order:
                return
            active.add(name)
            for dependency in known[name].get("depends_on", []):
                visit(dependency)
            active.remove(name)
            order.append(name)

        for name in known:
            visit(name)
        for adaptation in plan.get("reference_adaptations", []):
            reference = adaptation.get("repo")
            if reference not in self.entries or reference in ROLES:
                raise ValueError(
                    "Reference adaptations require a mapped read-only reference repository."
                )
            if adaptation.get("source_revision") != self.entries[reference]["head"]:
                raise ValueError(
                    "Reference source revision differs from the inspected checkout."
                )
            if not adaptation.get("license") or not adaptation.get("mechanism"):
                raise ValueError("Record reference license and adapted mechanism.")
            if adaptation.get("destination_task") not in known:
                raise ValueError(
                    "Reference adaptation needs a concrete destination module task."
                )
            if adaptation["evidence"].get("repo") != reference:
                raise ValueError(
                    "Reference evidence must come from the declared reference checkout."
                )
            self.evidence(adaptation["evidence"])
        for task in tasks:
            if task["component"] == "lm" and task.get("consumes_new_ops"):
                preceding = set()

                def ancestors(name):
                    for dependency in known[name].get("depends_on", []):
                        preceding.add(dependency)
                        ancestors(dependency)

                ancestors(task["id"])
                available = {
                    symbol
                    for t in tasks
                    if t["id"] in preceding and t["component"] == "ops"
                    for symbol in t.get("provides_ops", [])
                }
                if not set(task["consumes_new_ops"]).issubset(available):
                    raise ValueError(
                        "New LM operator calls need an earlier InfiniOps API task."
                    )
        if not plan.get("acceptance", {}).get("correctness") or not plan[
            "acceptance"
        ].get("end_to_end"):
            raise ValueError("Plan must define numerical and end-to-end acceptance.")
        self.plan = plan
        self.order = order
        return {"approved": True, "task_order": order}

    def validate_path(self, component, path):
        workspace = self.workspace(component)
        workspace.path(path)
        if component not in ROLES:
            raise ValueError("Reference frameworks are read-only.")
        if not any(fnmatch.fnmatchcase(path, g) for g in workspace.editable):
            raise ValueError("Path is not in the external editable set.")
        suffix = PurePosixPath(path).suffix.lower()
        if component != "ops" and (
            suffix in DEVICE_SUFFIXES
            or {"kernel", "kernels"}.intersection(PurePosixPath(path).parts)
        ):
            raise ValueError("Device kernel implementations belong in InfiniOps.")
        if (
            suffix in {".md", ".pdf", ".docx", ".html", ".rst"}
            or ".gitmodules" in PurePosixPath(path).parts
        ):
            raise ValueError(
                "Documents and dependency rewiring are outside development edits."
            )

    def write(self, component, path, content):
        if self.plan is None:
            raise ValueError(
                "Approve an evidence-backed architecture/module plan before writing."
            )
        self.validate_path(component, path)
        if not isinstance(content, str):
            raise ValueError("Source content must be text.")
        if component == "lm" and DEVICE_CODE.search(content):
            raise ValueError(
                "InfiniLM may call public operators, not embed device compute/runtime implementations."
            )
        if not any(
            t["component"] == component and path in t["paths"]
            for t in self.plan["tasks"]
        ):
            raise ValueError("Write is absent from the approved module plan.")
        self.workspace(component).write(path, content)

    def write_batch(self, changes):
        if not isinstance(changes, list) or not changes:
            raise ValueError(
                "A batch requires a nonempty list of planned source changes."
            )
        identities = [(item["repo"], item["path"]) for item in changes]
        if len(identities) != len(set(identities)):
            raise ValueError("A source path may appear only once per batch.")
        try:
            for change in changes:
                self.write(change["repo"], change["path"], change["content"])
        except Exception:
            self.settle(False)
            raise

    def pending(self):
        return {
            name: sorted(p.relative_to(w.root).as_posix() for p in w.pending)
            for name, w in self.workspaces.items()
            if w.pending
        }

    def changed(self):
        return any(w.has_source_changes() for w in self.workspaces.values())

    def settle(self, accepted):
        for workspace in self.workspaces.values():
            workspace.settle(accepted)
