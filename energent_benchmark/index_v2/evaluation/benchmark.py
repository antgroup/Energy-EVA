"""Prepare trading tasks, run an agent adapter, and score assessed results."""

import argparse
import json
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
import time

from dataset import load_dataset, prepare, read_json, read_rows, require
from scoring import DIMENSIONS, POLICY, ROOT, score

AXES = ("total", *DIMENSIONS)
RESULTS = ROOT / "results"


def json_line(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def export_fields(value):
    """Keep assessment errors without forwarding private judge settings from older inputs."""
    if isinstance(value, list):
        return [export_fields(item) for item in value]
    if isinstance(value, dict):
        return {k: export_fields(v) for k, v in value.items()
                if not k.lower().startswith("judge") or k in ("judgeErrors", "judgeErrorDimensions")}
    return value


def evaluate_subject(rows, subject, cases):
    require(len(rows) == len(cases), f"{subject}: expected {len(cases)} results")
    by_case = {r["caseId"]: r for r in rows}
    require(set(by_case) == {case["caseId"] for case in cases},
            f"{subject}: missing, unexpected or duplicate case")
    computed = []
    for case in cases:
        record = by_case[case["caseId"]]
        key = f"{subject}/{case['displayId']}"
        case_type = case["attributesJson"]["caseType"]
        require(record["subjectId"] == subject and record["displayId"] == case["displayId"]
                and record.get("caseType", case_type) == case_type, f"{key} metadata")
        try:
            values = score({**record, "caseType": case_type})
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{key}: {error}") from error
        result = {**record, **values}
        result.pop("caseType", None)
        computed.append(result)
    return computed


def leaderboard(records, manifest, axis):
    rows = []
    for agent in manifest["agents"]:
        scored = records[agent["id"]]
        values = [r["caseScore"] if axis == "total" else r["scores"][axis] for r in scored]
        usable = [v for v in values if v is not None]
        require(usable, f"No applicable cases for {agent['id']} {axis}")
        rows.append(dict(subjectId=agent["id"], subjectName=agent["name"], index=mean(usable),
                         applicableCases=len(usable), selectedCases=len(scored)))
    rows.sort(key=lambda r: -r["index"])
    return {
        "indexCode": axis + "Index", "dataset": manifest["datasetId"],
        "datasetVersion": manifest["datasetVersion"], "scoring": manifest["scoringStandard"],
        "targetModel": manifest["testedModel"],
        "ranking": [dict(rank=pos, **r) for pos, r in enumerate(rows, 1)],
    }


def summarize(records):
    rows = [r for group in records.values() for r in group]
    return {
        "modelEvents": sum(r["modelEvents"] for r in rows),
        "toolEvents": sum(r["toolEvents"] for r in rows),
        "excludedRequests": sum(r["excludedRequests"] for r in rows),
        "missingToken": sum(r["totalTokens"] is None for r in rows),
        "timeout": sum(r["runStatus"] == "超时" for r in rows),
        "zeros": sum(r["caseScore"] == 0 for r in rows),
        "judgeErrors": [[r["subjectId"], r["displayId"], d]
                        for r in rows for d in r["judgeErrorDimensions"]],
        "notApplicable": [[d, r["subjectId"], r["displayId"]]
                          for r in rows for d in DIMENSIONS if r["scores"][d] is None],
    }


def score_results(source, output):
    suite, cases = load_dataset()
    manifest = read_json(source / "manifest.json")
    require(manifest["datasetId"] == suite["datasetId"] and manifest["datasetVersion"] == suite["version"]
            and manifest["scoringRevision"] == POLICY["scoringRevision"]
            and manifest["scoringStandard"] == suite["scoringStandard"], "Version mismatch")
    ids = [agent["id"] for agent in manifest["agents"]]
    require(ids and len(ids) == len(set(ids)) == manifest["agentCount"]
            and all(re.fullmatch("[a-z0-9][a-z0-9_-]*", s) for s in ids), "Invalid agent IDs")
    require(manifest["caseCountPerAgent"] == len(cases)
            and manifest["executionCount"] == len(ids) * len(cases), "Bad execution count")
    records = {s: evaluate_subject(read_rows(source / s / "case-results.jsonl"), s, cases)
               for s in ids}
    boards = [leaderboard(records, manifest, k) for k in AXES]
    manifest["summary"] = summarize(records)
    output.mkdir(parents=True, exist_ok=False)
    for s, group in records.items():
        (output / s).mkdir()
        lines = (json_line(export_fields(row)) for row in group)
        (output / s / "case-results.jsonl").write_text("".join(lines), encoding="utf-8")
    for axis, board in zip(AXES, boards):
        write_json(output / f"{axis}-index.json", board)
    write_json(output / "manifest.json", export_fields(manifest))


def run_adapter(tasks, command, directory, timeout):
    """Each new process gets one request on stdin. The adapter owns its trace format."""
    require(command and timeout > 0, "Provide a command and a positive timeout")
    directory.mkdir(parents=True, exist_ok=False)
    failed = 0
    for task in tasks:
        path = directory / task["displayId"]
        path.mkdir()
        write_json(path / "request.json", task)
        start = time.monotonic()
        with (path / "response.txt").open("wb") as stdout, (path / "stderr.log").open("wb") as stderr:
            try:
                proc = subprocess.run(command, cwd=path, input=json_line(task).encode("utf-8"),
                                      stdout=stdout, stderr=stderr, timeout=timeout, check=False)
                code = proc.returncode
                status = "SUCCESS" if code == 0 else "ERROR"
            except subprocess.TimeoutExpired:
                code, status = None, "TIMEOUT"
        failed += int(status != "SUCCESS")
        write_json(path / "run.json", {"caseId": task["caseId"], "status": status,
                                      "exitCode": code, "durationMs": round((time.monotonic() - start) * 1000)})
    print(f"Completed {len(tasks)} processes. Errors or timeouts: {failed}.")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (("prepare", "Render requests for the configured markets"),
                              ("run", "Execute the adapter once per case")):
        p = sub.add_parser(action, help=help_text)
        p.add_argument("--bindings", type=Path, required=True)
        p.add_argument("--team", required=True)
        p.add_argument("--output", type=Path, required=True)
        if action == "run":
            p.add_argument("--timeout", type=int, required=True, help="Seconds per task")
            p.add_argument("--adapter", nargs=argparse.REMAINDER, required=True)
    calc = sub.add_parser("score", help="Compute case scores and the five rankings")
    calc.add_argument("--results", type=Path, default=RESULTS)
    calc.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "score":
        score_results(args.results, args.output)
    else:
        tasks = prepare(read_json(args.bindings), args.team)
        if args.action == "prepare":
            with args.output.open("x", encoding="utf-8") as f:
                f.writelines(map(json_line, tasks))
        else:
            return run_adapter(tasks, args.adapter, args.output, args.timeout)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        sys.exit(f"Benchmark: {exc}")
