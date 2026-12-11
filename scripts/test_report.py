#!/usr/bin/env python3
"""The report of a test-everything.sh run, from its logs.

    python3 scripts/test_report.py .test-logs            # writes report.md and report.json
    python3 scripts/test_report.py .test-logs --publish test-results
    python3 scripts/test_report.py .test-logs --coverage .test-logs/coverage --publish coverage

It reads `results.tsv` (stage, result, seconds, written by test-everything.sh)
and each stage's log, and writes:

- the result of every stage;
- the model table: each registry decoder on CPU and GPU, in float32 against
  transformers and in GGUF against llama.cpp, from the "vs transformers",
  "vs llama.cpp" and "not tested in ..." lines registry_decoder_parity prints;
- what did not run on this machine and why (no AVX2, a GPU too small, ...),
  which is listed but does not fail the run;
- any other skipped test, which fails the run: a check that did not run is
  not a pass;
- the failed tests.

Exits 1 when a test was skipped for a reason that is not about the machine.

`--coverage <dir>` adds the coverage summary and gaps from that run
(`gaps.md`, written by scripts/coverage_gaps.py).

`--publish <branch>` commits the report as README.md, and the JSON as
history/<date>.json, to that branch of `origin` and pushes it. Local paths are
replaced by `~` and `.` first, since the branch is public.
"""

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Reasons a test cannot run on this machine. Listed, not failed: the fix is
# hardware, and on a machine that has it the test runs.
MACHINE = re.compile(
    r"AVX2|FMA|too large for this GPU|needs about \d+ GB|this machine has|"
    r"no int8 activations|no tensor cores|no f16 KV|64-bit builds|skipped on CI",
    re.I,
)

# What each runner prints for a skipped test.
SKIP = re.compile(
    r"(^|[^a-z_])skipp(ing|ed)\b|--- SKIP|\.\.\. skipped|\[SKIP\]|Skipped: *[1-9]|Not Run",
    re.I,
)

PARITY = re.compile(
    r"^(?:test \S+ \.\.\. )?(?P<model>[a-z0-9][a-z0-9.\-]*)\s+(?P<device>Cpu|Wgpu)"
    r"(?: (?P<kind>f32|GGUF) vs (?P<ref>transformers|llama\.cpp): worst (?P<worst>\S+), "
    r"(?P<tokens>\d+) greedy tokens matched, (?P<failures>\d+) failure"
    r"|: not tested in (?P<nt_kind>float32|GGUF): (?P<why>.*)"
    r"|: does not load: (?P<error>.*))"
)

COLUMNS = [("Cpu", "f32"), ("Wgpu", "f32"), ("Cpu", "GGUF"), ("Wgpu", "GGUF")]
COLUMN_NAMES = ["CPU float32", "GPU float32", "CPU GGUF", "GPU GGUF"]


def scrub(text: str) -> str:
    """Local paths out, for a public branch."""
    text = text.replace(str(ROOT), ".")
    home = os.path.expanduser("~")
    return text.replace(home, "~")


def stages(logdir: Path):
    out = []
    tsv = logdir / "results.tsv"
    if tsv.exists():
        for line in tsv.read_text().splitlines():
            name, result, seconds = line.split("\t")
            out.append({"stage": name, "result": result, "seconds": int(seconds)})
    return out


def parity(logs):
    table = {}
    for _, text in logs:
        for line in text.splitlines():
            m = PARITY.match(line.strip())
            if not m:
                continue
            row = table.setdefault(m["model"], {})
            if m["kind"]:
                key = (m["device"], m["kind"])
                ok = m["failures"] == "0"
                row[key] = {
                    "status": "pass" if ok else "FAIL",
                    "worst": m["worst"],
                    "tokens": int(m["tokens"]),
                    "reference": m["ref"],
                }
            elif m["nt_kind"]:
                kind = "f32" if m["nt_kind"] == "float32" else "GGUF"
                why = re.sub(r"\s*\((Failed|loading|out of).*$", "", m["why"]).strip()
                row[(m["device"], kind)] = {"status": "not tested", "why": why}
            else:
                # Which format failed to load is in the test name, which the
                # line does not carry; the matching "vs" line never comes.
                row.setdefault((m["device"], "load"), {"status": "FAIL", "why": m["error"][:200]})
    return table


def skips(logs):
    machine, unexpected = [], []
    for stage, text in logs:
        for line in text.splitlines():
            # A runner's tally with nothing skipped, such as dotnet's "Skipped: 0".
            line = re.sub(r"Skipped: *0\b", "", line)
            if not SKIP.search(line) or "not tested in" in line:
                continue
            entry = f"{stage}: {line.strip()}"
            (machine if MACHINE.search(line) else unexpected).append(entry)
    return sorted(set(machine)), sorted(set(unexpected))


def failures(logs):
    out = []
    for stage, text in logs:
        listing = False
        for line in text.splitlines():
            # cargo test ends a failing binary with "failures:" and the names,
            # indented, which survives --nocapture splitting "test x ... FAILED".
            if line == "failures:":
                listing = True
                continue
            if listing:
                if m := re.match(r"^    (\S+)$", line):
                    out.append(f"{stage}: {m.group(1)}")
                elif line.startswith("test result:"):
                    listing = False
                continue
            m = re.match(r"^test (\S+) \.\.\. FAILED", line) or re.match(r"^\s*FAIL\s+(.*)", line) \
                or re.match(r"^--- FAIL: (\S+)", line) or re.match(r"^\s*\[FAIL\] (.*)", line)
            if m:
                out.append(f"{stage}: {m.group(1).strip()}")
    return sorted(set(out))


def machine_info():
    cpu = platform.processor()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    memory = ""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                memory = f"{int(line.split()[1]) / 1e6:.0f} GB"
    except OSError:
        pass
    gpu = ""
    try:
        gpu = subprocess.run(["sh", "-c", "lspci | grep -iE 'vga|3d' | head -1 | cut -d: -f3"],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return {"cpu": cpu, "memory": memory, "gpu": gpu, "os": platform.platform()}


def cell(entry):
    if not entry:
        return "not run"
    if entry["status"] == "pass":
        return f"✓ {entry['tokens']} tokens, worst {entry['worst']}"
    if entry["status"] == "not tested":
        return f"not tested: {entry['why']}"
    return f"**FAIL** {entry.get('why', '')}".strip()


def markdown(report):
    r = report
    lines = [
        f"# Test run {r['date']}",
        "",
        f"Commit `{r['commit']}` · {r['machine']['cpu']} · {r['machine']['memory']} · {r['machine']['gpu']}",
        "",
        f"**{'Everything passed' if r['ok'] else 'FAILED'}**: "
        f"{sum(s['result'] == 'pass' for s in r['stages'])} of {len(r['stages'])} stages passed, "
        f"{len(r['failures'])} failed tests, {len(r['unexpected_skips'])} unexpected skips.",
        "",
        "## Stages",
        "",
        "| Stage | Result | Time |",
        "|---|---|---|",
    ]
    for s in r["stages"]:
        lines.append(f"| {s['stage']} | {s['result']} | {s['seconds'] // 60} min |")
    lines += [
        "",
        "## Models",
        "",
        "Float32 against transformers, GGUF against llama.cpp: greedy tokens matched "
        "and the largest difference (logits for float32, log-probabilities for GGUF).",
        "",
        "| Model | " + " | ".join(COLUMN_NAMES) + " |",
        "|---|" + "---|" * len(COLUMNS),
    ]
    for model, row in sorted(r["models"].items()):
        lines.append(f"| {model} | " + " | ".join(cell(row.get(f"{d} {k}")) for d, k in COLUMNS) + " |")
    if r["failures"]:
        lines += ["", "## Failed tests", ""] + [f"- {f}" for f in r["failures"]]
    if r["unexpected_skips"]:
        lines += ["", "## Skipped (fails the run)", ""] + [f"- {s}" for s in r["unexpected_skips"]]
    if r["not_on_this_machine"]:
        lines += ["", "## Not run on this machine", "",
                  "These need hardware this machine lacks; on a machine that has it they run.", ""]
        lines += [f"- {s}" for s in r["not_on_this_machine"]]
    return scrub("\n".join(lines)) + "\n"


def publish(logdir: Path, branch: str, readme: str, data: dict):
    """Commits the report to `branch` of origin, in a worktree of its own."""
    work = ROOT / "target" / f"publish-{branch}"
    git = lambda *a, cwd=ROOT: subprocess.run(["git", *a], cwd=cwd, check=True)
    if work.exists():
        subprocess.run(["git", "worktree", "remove", "--force", str(work)], cwd=ROOT)
        shutil.rmtree(work, ignore_errors=True)
    have = subprocess.run(["git", "fetch", "origin", branch], cwd=ROOT).returncode == 0
    if have:
        git("worktree", "add", "--detach", str(work), "FETCH_HEAD")
    else:
        git("worktree", "add", "--detach", str(work))
        git("checkout", "--orphan", branch, cwd=work)
        git("rm", "-rf", "--quiet", ".", cwd=work)
    (work / "README.md").write_text(readme)
    (work / "history").mkdir(exist_ok=True)
    (work / "history" / f"{data['date']}.json").write_text(scrub(json.dumps(data, indent=1)) + "\n")
    git("add", "README.md", "history", cwd=work)
    git("commit", "--quiet", "-m", f"{branch} {data['date']} {data['commit']}", cwd=work)
    git("push", "origin", f"HEAD:refs/heads/{branch}", cwd=work)
    git("worktree", "remove", str(work))


def commit(logdir: Path) -> str:
    """The commit the run tested, as recorded when it started."""
    recorded = logdir / "commit"
    if recorded.exists():
        return recorded.read_text().strip()
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logdir", type=Path)
    p.add_argument("--coverage", metavar="DIR", type=Path)
    p.add_argument("--publish", metavar="BRANCH")
    a = p.parse_args()

    logs = [(f.stem, f.read_text(errors="replace")) for f in sorted(a.logdir.glob("*.log"))]
    ran = {s["stage"] for s in stages(a.logdir)}
    logs = [(s, t) for s, t in logs if s in ran]
    table = parity(logs)
    machine, unexpected = skips(logs)
    report = {
        "date": datetime.date.today().isoformat(),
        "commit": commit(a.logdir),
        "machine": machine_info(),
        "stages": stages(a.logdir),
        "models": {m: {f"{d} {k}": v for (d, k), v in row.items()} for m, row in table.items()},
        "failures": failures(logs),
        "unexpected_skips": unexpected,
        "not_on_this_machine": machine,
    }
    report["ok"] = (all(s["result"] == "pass" for s in report["stages"])
                    and not report["failures"] and not unexpected)
    readme = markdown(report)
    if a.coverage:
        gaps = a.coverage / "gaps.md"
        readme += "\n## Coverage\n\n" + (scrub(gaps.read_text()) if gaps.exists() else "No coverage report was written.\n")
    (a.logdir / "report.md").write_text(readme)
    (a.logdir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    if a.publish:
        publish(a.logdir, a.publish, readme, report)
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
