#!/usr/bin/env python3
"""The testing gaps in a coverage run, by area, from `llvm-cov export` JSON.

    python3 scripts/coverage_gaps.py coverage.json gaps.md \
        [--history coverage-history.csv --commit abc1234]

gaps.md has the totals, a table per crate and per area (CPU kernels, quantised
formats, GPU, each model family, loaders, tokenizers, bindings, CLI), and for
each area the functions no test ran, largest first. A generic function counts as
run when any of its instantiations ran. --history appends the totals to a CSV,
one line per run.

`test-everything.sh --coverage` runs this at the end.
"""
import argparse
import csv
import datetime
import json
import os
import re
from collections import defaultdict

# First match wins: the more specific areas come first.
AREAS = [
    ("CPU kernels, x86 (AVX2)", r"/cpu/kernels/x86/"),
    ("CPU kernels, scalar", r"/cpu/kernels/scalar/"),
    ("CPU kernels, shared", r"/cpu/kernels/"),
    ("Quantised formats", r"(quant|/gguf|kjq|/q[0-9]_)"),
    ("GPU", r"(/gpu_ops/|/gpu/|wgpu)"),
    ("CPU ops", r"/cpu/"),
    ("Tokenizers", r"tokeniz"),
    ("Weights and loaders", r"(/weights|loader|pytorch|safetensors|/pipeline/)"),
    ("Models: {}", r"kjarni-models/src/models/([a-z0-9_]+)"),
    ("Models, shared", r"kjarni-models/"),
    ("Bindings (FFI)", r"kjarni-ffi/"),
    ("CLI", r"kjarni-cli/"),
    ("WASM bindings", r"kjarni-wasm/"),
    ("Search and RAG", r"(kjarni-rag/|/indexer/|/searcher|folder_search)"),
    ("Library API", r"crates/kjarni/"),
    ("Transformer core", r"kjarni-transformers/"),
]


def area_of(path):
    for name, pattern in AREAS:
        m = re.search(pattern, path)
        if m:
            return name.format(*m.groups()) if "{}" in name else name
    return "Other"


def crate_of(path):
    m = re.search(r"crates/([^/]+)/", path)
    return m.group(1) if m else "other"


def short(path):
    i = path.find("crates/")
    return path[i:] if i >= 0 else path


ESCAPES = {"$LT$": "<", "$GT$": ">", "$u20$": " ", "$u27$": "'", "$u5b$": "[", "$u5d$": "]",
           "$u7b$": "{", "$u7d$": "}", "$u7e$": "~", "$LP$": "(", "$RP$": ")", "$RF$": "&",
           "$BP$": "*", "$C$": ",", "$u3b$": ";", "$u2b$": "+", "$u22$": '"', "..": "::"}


def demangle(name):
    """Rust's legacy mangling (_ZN...E) as a readable path, without the hash."""
    name = name.split(":", 1)[1] if re.match(r"^[^_].*\.rs:", name) else name
    if not name.startswith("_ZN"):
        return name
    parts, i = [], 3
    while i < len(name) and name[i].isdigit():
        j = i
        while name[j].isdigit():
            j += 1
        n = int(name[i:j])
        parts.append(name[j:j + n])
        i = j + n
    if parts and re.fullmatch(r"h[0-9a-f]{16}", parts[-1]):
        parts.pop()
    out = "::".join(parts)
    for k, v in ESCAPES.items():
        out = out.replace(k, v)
    return out.replace("_$", "$").lstrip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("out")
    ap.add_argument("--history")
    ap.add_argument("--commit", default="")
    ap.add_argument("--top", type=int, default=25, help="uncovered functions listed per area")
    args = ap.parse_args()

    data = json.load(open(args.export))["data"][0]
    totals = data["totals"]

    # Lines per crate and per area, from the per-file summaries.
    def bucket():
        return {"count": 0, "covered": 0}
    by_crate, by_area = defaultdict(bucket), defaultdict(bucket)
    for f in data["files"]:
        lines = f["summary"]["lines"]
        for key, table in ((crate_of(f["filename"]), by_crate), (area_of(f["filename"]), by_area)):
            table[key]["count"] += lines["count"]
            table[key]["covered"] += lines["covered"]

    # Functions, one entry per source location however many instantiations.
    funcs = {}
    for fn in data["functions"]:
        if not fn.get("filenames") or not fn.get("regions"):
            continue
        path = fn["filenames"][0]
        first = fn["regions"][0]
        key = (path, first[0])
        size = max(r[2] for r in fn["regions"] if r[5] == 0) - first[0] + 1
        entry = funcs.setdefault(key, {"path": path, "line": first[0], "size": size,
                                       "name": demangle(fn["name"]), "ran": False})
        entry["ran"] |= fn["count"] > 0
        entry["size"] = max(entry["size"], size)
    unrun = defaultdict(list)
    fn_by_area = defaultdict(lambda: [0, 0])
    for f in funcs.values():
        a = area_of(f["path"])
        fn_by_area[a][0] += 1
        fn_by_area[a][1] += f["ran"]
        if not f["ran"]:
            unrun[a].append(f)

    def pct(covered, count):
        return 100.0 * covered / count if count else 100.0

    t = {k: totals[k] for k in ("lines", "functions", "regions")}
    md = ["# Coverage gaps", ""]
    md.append(f"Commit {args.commit}, {datetime.date.today()}. Library code only: tests, "
              "benches, examples and dependencies are left out.")
    md.append("")
    md.append("| | covered | total | % |\n|---|---:|---:|---:|")
    for k in ("lines", "functions", "regions"):
        md.append(f"| {k} | {t[k]['covered']} | {t[k]['count']} | {t[k]['percent']:.1f} |")
    md += ["", "## By crate", "", "| crate | lines | covered | % |", "|---|---:|---:|---:|"]
    for c, v in sorted(by_crate.items(), key=lambda kv: pct(kv[1]["covered"], kv[1]["count"])):
        md.append(f"| {c} | {v['count']} | {v['covered']} | {pct(v['covered'], v['count']):.1f} |")
    md += ["", "## By area", "",
           "Lowest first. Functions not run counts source functions no test reached.", "",
           "| area | lines % | lines not run | functions not run |", "|---|---:|---:|---:|"]
    order = sorted(by_area, key=lambda a: pct(by_area[a]["covered"], by_area[a]["count"]))
    for a in order:
        v = by_area[a]
        total, ran = fn_by_area.get(a, (0, 0))
        md.append(f"| {a} | {pct(v['covered'], v['count']):.1f} | {v['count'] - v['covered']} "
                  f"| {total - ran} of {total} |")
    md += ["", "## Functions no test runs, by area", "",
           f"Largest first, up to {args.top} per area. Kernels for other CPUs (NEON) and "
           "the wasm32 build are not compiled here, so they appear in neither the totals "
           "nor this list; the arm and wasm stages test them.", ""]
    for a in order:
        fs = sorted(unrun.get(a, []), key=lambda f: -f["size"])
        if not fs:
            continue
        md += [f"### {a} ({len(fs)})", ""]
        for f in fs[:args.top]:
            md.append(f"- `{f['name']}` ({f['size']} lines), {short(f['path'])}:{f['line']}")
        if len(fs) > args.top:
            md.append(f"- and {len(fs) - args.top} more")
        md.append("")
    open(args.out, "w").write("\n".join(md) + "\n")

    if args.history:
        new = not os.path.exists(args.history)
        with open(args.history, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["date", "commit", "lines_pct", "functions_pct", "regions_pct",
                            "lines_covered", "lines_total"])
            w.writerow([datetime.date.today().isoformat(), args.commit,
                        f"{t['lines']['percent']:.2f}", f"{t['functions']['percent']:.2f}",
                        f"{t['regions']['percent']:.2f}", t["lines"]["covered"], t["lines"]["count"]])
    print(f"  lines {t['lines']['percent']:.1f}%  functions {t['functions']['percent']:.1f}%  "
          f"regions {t['regions']['percent']:.1f}%  -> {args.out}")


if __name__ == "__main__":
    main()
