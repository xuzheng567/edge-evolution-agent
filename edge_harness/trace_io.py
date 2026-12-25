"""Explicit trace normalization; never infer CSV timestamp units or GPU events."""

import csv
import json
import sqlite3
from pathlib import Path


def read_csv_trace(path, columns, time_unit):
    factor = {"ns": 0.001, "us": 1.0, "ms": 1000.0}.get(time_unit)
    if factor is None or not {"name", "start", "end", "device", "process"}.issubset(
        columns
    ):
        raise ValueError(
            "CSV import needs explicit timestamp units and name/start/end/device/process column mapping."
        )
    events = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            start, end = float(row[columns["start"]]), float(row[columns["end"]])
            if end < start:
                raise ValueError("Trace end precedes start.")
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": row[columns["name"]],
                    "ts": start * factor,
                    "dur": (end - start) * factor,
                    "pid": row[columns["process"]],
                    "args": {"device": row[columns["device"]]},
                }
            )
    return {"traceEvents": events}


def read_nsys_sqlite(path):
    connection = sqlite3.connect(
        "file:" + str(Path(path).resolve().as_posix()) + "?mode=ro", uri=True
    )
    try:
        tables = {
            r[0]
            for r in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if not {"CUPTI_ACTIVITY_KIND_KERNEL", "StringIds"}.issubset(tables):
            raise ValueError(
                "Unsupported Nsight SQLite schema or no device kernel table."
            )
        columns = {
            r[1]
            for r in connection.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")
        }
        if not {"start", "end", "demangledName", "deviceId", "globalPid"}.issubset(
            columns
        ):
            raise ValueError(
                "Inspect the installed Nsight export schema before importing it."
            )
        names = dict(connection.execute("SELECT id,value FROM StringIds"))
        events = []
        for start, end, name, device, process in connection.execute(
            "SELECT start,end,demangledName,deviceId,globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ):
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": names.get(name, str(name)),
                    "ts": start / 1000,
                    "dur": (end - start) / 1000,
                    "pid": process,
                    "args": {"device": device},
                }
            )
        return {"traceEvents": events}
    finally:
        connection.close()


def read_trace(path, format="chrome", columns=None, time_unit=None):
    if format == "chrome":
        return json.loads(Path(path).read_text(encoding="utf-8"))
    if format == "nsys_sqlite":
        return read_nsys_sqlite(path)
    if format == "csv":
        return read_csv_trace(path, columns or {}, time_unit)
    raise ValueError("Unsupported trace format; add a tested importer.")
