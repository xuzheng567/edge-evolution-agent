# Controller primitives preserved from the earlier harness prototype.
import fnmatch
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path


class Journal:
    def __init__(self, output):
        self.output = output
        output.mkdir(parents=True, exist_ok=False)

    def emit(self, kind, **data):
        event = {"time": time.time(), "kind": kind, **data}
        with (self.output / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        with (self.output / "agent.log").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")


class Workspace:
    def __init__(self, root, editable):
        self.root = root.resolve(strict=True)
        self.editable = editable
        self.best = {}
        self.pending = set()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        )
        top = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], cwd=root, text=True
        ).strip()
        if Path(top).resolve() != self.root:
            raise ValueError("The candidate path must be the Git worktree root.")
        if status.strip():
            raise ValueError("The evaluation worktree must start clean.")

    def path(self, value):
        rel = Path(value)
        if rel.is_absolute() or ".." in rel.parts or ".git" in rel.parts:
            raise ValueError("Path is outside the permitted workspace.")
        p = self.root / rel
        if p.is_symlink() or not p.resolve().is_relative_to(self.root):
            raise ValueError("Symlinks cannot escape the workspace.")
        return p

    def write(self, path, content):
        p = self.path(path)
        rel = p.relative_to(self.root).as_posix()
        if not any(fnmatch.fnmatchcase(rel, g) for g in self.editable):
            raise ValueError("File is not in the editable path set.")
        if p not in self.best:
            self.best[p] = p.read_bytes() if p.exists() else None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8", newline="\n")
        self.pending.add(p)

    def settle(self, accepted):
        for p in self.pending:
            if accepted:
                self.best[p] = p.read_bytes()
            elif self.best[p] is None:
                p.unlink(missing_ok=True)
            else:
                p.write_bytes(self.best[p])
        self.pending.clear()

    def has_source_changes(self):
        # read_text exposes universal newlines to the model. Rewriting that
        # identical text must not consume a costly build/model-test round.
        return any(
            self.best[p] is None
            or p.read_bytes().replace(b"\r\n", b"\n")
            != self.best[p].replace(b"\r\n", b"\n")
            for p in self.pending
        )


class ModelClient:
    def __init__(
        self, endpoint, model, journal, max_tokens=4096, options=None, timeout=180
    ):
        self.endpoint = endpoint.rstrip("/") + "/chat/completions"
        self.model = model
        self.journal = journal
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.tokens = 0
        self.options = options or {}
        if {"model", "messages", "max_tokens"}.intersection(self.options):
            raise ValueError(
                "Model options cannot replace identity, context or budget."
            )

    def next(self, messages):
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        body.update(self.options)
        self.journal.emit("model_request", body=body)
        headers = {"Content-Type": "application/json"}
        if os.environ.get("EDGE_AGENT_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["EDGE_AGENT_API_KEY"]
        request = urllib.request.Request(
            self.endpoint, data=json.dumps(body).encode(), headers=headers
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        self.tokens += result.get("usage", {}).get("total_tokens", 0)
        self.journal.emit("model_response", body=result)
        content = result["choices"][0]["message"]["content"]
        # Some local reasoning services return a textual thinking prefix when
        # no server-side reasoning parser is configured. Keep raw evidence above,
        # but send only the validated JSON action back into the tool conversation.
        try:
            json.loads(content)
            return content
        except (ValueError, TypeError):
            pass
        if isinstance(content, str) and "</think>" in content:
            candidate = content.split("</think>", 1)[1].strip()
            try:
                json.loads(candidate)
                return candidate
            except ValueError:
                pass
        return content
