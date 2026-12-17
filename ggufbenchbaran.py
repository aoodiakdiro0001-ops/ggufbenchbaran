#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ggufbenchbaran - memory, speed and context stability for GGUF models.

    ggufbench run --model ./m.gguf --llama-bin ./llama-cli --ctx 4096,16384,32768 --suite ./prompts.json
    ggufbench diff --baseline run_1.json --candidate run_2.json

Python 3.8+ standard library (psutil, nvidia-smi and llama-cli are optional).
"""
import argparse
import json
import sys

import runner
import telemetry

VERSION = "1.0.0"


def parse_contexts(value):
    return [int(part) for part in str(value).split(",") if part.strip()]


def render_report(report):
    lines = ["ggufbenchbaran %s - GGUF memory/speed/stability" % VERSION,
             "model: %s · bin: %s · ctx: %s" % (
                 report["model"], report["llama_bin"],
                 ",".join(str(ctx) for ctx in report["contexts"])),
             "%-7s %-6s %-4s %-8s %-6s %-9s %-9s %s" % (
                 "ctx", "prompt", "exit", "wall_ms", "tps", "peak_rss", "peak_vram", "oom")]
    for row in report["rows"]:
        lines.append("%-7d %-6d %-4d %-8d %-6s %-9s %-9s %s" % (
            row["ctx"], row["prompt"], row["exit"], row["wall_ms"],
            "-" if row["tps"] is None else "%.1f" % row["tps"],
            "%.0f MB" % row["peak_rss_mb"],
            "-" if row["peak_vram_mb"] is None else "%.0f MB" % row["peak_vram_mb"],
            "YES" if row["oom"] else "no"))
    lines.append("context stability: %.0f%%" % (report["context_stability"] * 100))
    lines.append("report: %s" % report["path"])
    return "\n".join(lines)


def render_diff(result):
    lines = ["ggufbenchbaran %s - diff" % VERSION,
             "%-7s %-6s %-8s %-8s %-10s %s" % ("ctx", "prompt", "tps old", "tps new", "delta", "rss")]
    for row in result["rows"]:
        lines.append("%-7d %-6s %-8s %-8s %-10s %s -> %s" % (
            row["ctx"], row.get("prompt"),
            "-" if row["tps_old"] is None else "%.1f" % row["tps_old"],
            "-" if row["tps_new"] is None else "%.1f" % row["tps_new"],
            "-" if row.get("speed_pct") is None else "%+.1f%%" % row["speed_pct"],
            row["rss_old"], row["rss_new"]))
    if result["findings"]:
        lines.append("")
        for finding in result["findings"]:
            lines.append("[%s] ctx %s: %s" % (finding["severity"], finding["ctx"],
                                              finding["detail"]))
    else:
        lines.append("no regression detected.")
    return "\n".join(lines)


def cmd_run(args):
    try:
        prompts = runner.load_suite(args.suite)
    except (OSError, ValueError) as error:
        print("cannot read the suite: %s" % error, file=sys.stderr)
        return 2
    if not prompts:
        print("the suite has no prompts", file=sys.stderr)
        return 2
    report = runner.run(args.model, args.llama_bin, parse_contexts(args.ctx), prompts,
                        max_tokens=args.max_tokens, timeout=args.timeout, out_dir=args.out)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_report(report))
    return 0 if report["context_stability"] >= 1.0 else 1


def cmd_diff(args):
    try:
        with open(args.baseline, encoding="utf-8") as fh:
            baseline = json.load(fh)
        with open(args.candidate, encoding="utf-8") as fh:
            candidate = json.load(fh)
    except (OSError, ValueError) as error:
        print("cannot read a report: %s" % error, file=sys.stderr)
        return 2
    result = runner.diff_reports(baseline, candidate, speed_drop_pct=args.speed_drop)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render_diff(result))
    return 1 if any(item["severity"] == "FAIL" for item in result["findings"]) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ggufbenchbaran",
        description="Measure GGUF memory, speed and context stability locally.")
    parser.add_argument("--version", action="version", version="ggufbenchbaran " + VERSION)
    sub = parser.add_subparsers(dest="command")

    run_cmd = sub.add_parser("run", help="run llama-cli for each context size")
    run_cmd.add_argument("--model", required=True)
    run_cmd.add_argument("--llama-bin", required=True)
    run_cmd.add_argument("--ctx", default="4096,16384")
    run_cmd.add_argument("--suite", required=True)
    run_cmd.add_argument("--max-tokens", type=int, default=64)
    run_cmd.add_argument("--timeout", type=int, default=120)
    run_cmd.add_argument("--out", default=".")
    run_cmd.add_argument("--json", action="store_true")

    diff_cmd = sub.add_parser("diff", help="compare two runs")
    diff_cmd.add_argument("--baseline", required=True)
    diff_cmd.add_argument("--candidate", required=True)
    diff_cmd.add_argument("--speed-drop", type=float, default=10.0)
    diff_cmd.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "diff":
        return cmd_diff(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
