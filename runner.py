# -*- coding: utf-8 -*-
"""Run llama-cli per context size and record speed, memory and failures."""
import json
import os
import re
import subprocess
import time

import telemetry

TPS = re.compile(r"([\d.]+)\s+tokens per second")
OOM = re.compile(r"out of memory|failed to allocate|allocate failed|cannot allocate", re.I)


def load_suite(path):
    """A prompts JSON: a list of strings, or {"prompts": [...]} (dicts allowed)."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data.get("prompts") or data.get("suite") or []
    prompts = []
    for item in data:
        if isinstance(item, dict):
            prompts.append(str(item.get("prompt", item.get("text", ""))))
        else:
            prompts.append(str(item))
    return [prompt for prompt in prompts if prompt.strip()]


def parse_tokens_per_second(text):
    matches = TPS.findall(text or "")
    return float(matches[-1]) if matches else None


def run_with_telemetry(command, timeout=120, interval=0.2, popen=None,
                       sleep=time.sleep, clock=time.time):
    """Run a command, sampling memory until it exits (or the timeout kills it)."""
    popen = popen or subprocess.Popen
    started = clock()
    proc = popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    samples = []
    timed_out = False
    while proc.poll() is None:
        if clock() - started > timeout:
            proc.kill()
            timed_out = True
            break
        samples.append(telemetry.memory_snapshot(proc.pid))
        sleep(interval)
    stdout, stderr = proc.communicate()
    return {"exit": proc.returncode, "stdout": stdout or "", "stderr": stderr or "",
            "wall_ms": int((clock() - started) * 1000), "timed_out": timed_out,
            "samples": samples}


def run_case(llama_bin, model, ctx, prompt, max_tokens=64, timeout=120, run=None):
    """One (context size, prompt) execution with its measurements."""
    command = [llama_bin, "-m", model, "-c", str(ctx), "-n", str(max_tokens),
               "--seed", "42", "-p", prompt]
    result = (run or run_with_telemetry)(command, timeout=timeout)
    output = (result["stdout"] or "") + (result["stderr"] or "")
    stats = telemetry.summarize(result["samples"])
    oom = bool(OOM.search(output)) and result["exit"] != 0
    return {"ctx": ctx, "exit": result["exit"], "timed_out": result["timed_out"],
            "wall_ms": result["wall_ms"], "tps": parse_tokens_per_second(output),
            "output_chars": len(result["stdout"] or ""), "oom": oom,
            "peak_rss_mb": stats["peak_rss_mb"], "peak_vram_mb": stats["peak_vram_mb"],
            "min_available_mb": stats["min_available_mb"]}


def run(model, llama_bin, contexts, prompts, max_tokens=64, timeout=120,
        out_dir=".", run=None):
    """All context sizes; stops increasing the context after an OOM or timeout."""
    rows = []
    for ctx in contexts:
        for index, prompt in enumerate(prompts, 1):
            row = run_case(llama_bin, model, ctx, prompt, max_tokens, timeout, run)
            row["prompt"] = index
            rows.append(row)
            if row["oom"] or row["timed_out"]:
                break
    completed = sum(1 for ctx in contexts
                    if any(row["ctx"] == ctx and row["exit"] == 0 for row in rows))
    report = {"tool": "ggufbenchbaran", "model": model, "llama_bin": llama_bin,
              "contexts": contexts, "rows": rows,
              "context_stability": round(completed / len(contexts), 3) if contexts else 0.0}
    os.makedirs(out_dir, exist_ok=True)
    name = "ggufbench-%s-%s.json" % (
        os.path.basename(model).replace(".gguf", ""), time.strftime("%Y%m%d-%H%M%S"))
    path = os.path.join(out_dir, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    report["path"] = path
    return report


def diff_reports(baseline, candidate, speed_drop_pct=10.0):
    """Compare two runs: speed regressions and new out-of-memory cases."""
    rows, findings = [], []
    old_rows = {(row["ctx"], row.get("prompt")): row for row in baseline.get("rows", [])}
    for row in candidate.get("rows", []):
        old = old_rows.get((row["ctx"], row.get("prompt")))
        if not old:
            continue
        compared = {"ctx": row["ctx"], "prompt": row.get("prompt"),
                    "tps_old": old.get("tps"), "tps_new": row.get("tps"),
                    "rss_old": old.get("peak_rss_mb"), "rss_new": row.get("peak_rss_mb"),
                    "oom_new": row.get("oom")}
        if old.get("tps") and row.get("tps"):
            compared["speed_pct"] = round((row["tps"] - old["tps"]) / old["tps"] * 100, 1)
            if compared["speed_pct"] <= -speed_drop_pct:
                findings.append({"severity": "WARN", "ctx": row["ctx"],
                                 "detail": "speed dropped %.1f%%" % compared["speed_pct"]})
        if row.get("oom") and not old.get("oom"):
            findings.append({"severity": "FAIL", "ctx": row["ctx"],
                             "detail": "new out-of-memory"})
        rows.append(compared)
    return {"rows": rows, "findings": findings}
