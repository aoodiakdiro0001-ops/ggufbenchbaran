# -*- coding: utf-8 -*-
"""Memory/VRAM sampling without a hard dependency on psutil."""
import os
import re
import shutil
import subprocess
import sys

PAGE = re.compile(r"page size of (\d+) bytes")
FREE = re.compile(r"Pages free:\s+(\d+)")
INACTIVE = re.compile(r"Pages inactive:\s+(\d+)")


def _run(command, timeout=10):
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return proc.stdout if proc.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _psutil():
    try:
        import psutil
        return psutil
    except ImportError:
        return None


def process_rss_mb(pid=None):
    """Resident memory of one process, in MB (psutil, ps or /proc)."""
    pid = pid or os.getpid()
    psutil = _psutil()
    if psutil is not None:
        try:
            return psutil.Process(pid).memory_info().rss / (1024 * 1024)
        except Exception:
            pass
    if sys.platform == "darwin":
        out = _run(["ps", "-o", "rss=", "-p", str(pid)])
        try:
            return int(out.strip()) / 1024.0
        except ValueError:
            return 0.0
    try:
        with open("/proc/%d/status" % pid, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def available_mb():
    """System memory that can still be allocated, in MB."""
    psutil = _psutil()
    if psutil is not None:
        try:
            return psutil.virtual_memory().available / (1024 * 1024)
        except Exception:
            pass
    if sys.platform == "darwin":
        out = _run(["vm_stat"])
        page = PAGE.search(out)
        free = FREE.search(out)
        inactive = INACTIVE.search(out)
        if page and free:
            size = int(page.group(1))
            pages = int(free.group(1)) + (int(inactive.group(1)) if inactive else 0)
            return pages * size / (1024 * 1024)
        return 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def gpu_vram_mb():
    """Used GPU memory if a vendor tool exists, else None."""
    if shutil.which("nvidia-smi"):
        out = _run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        try:
            return float(out.strip().splitlines()[0])
        except (ValueError, IndexError):
            return None
    if shutil.which("rocm-smi"):
        out = _run(["rocm-smi", "--showmeminfo", "vram"])
        match = re.search(r"(\d+)", out)
        return int(match.group(1)) / (1024 * 1024) if match else None
    return None


def memory_snapshot(pid=None):
    return {"rss_mb": round(process_rss_mb(pid), 1),
            "available_mb": round(available_mb(), 1),
            "vram_mb": gpu_vram_mb()}


def summarize(samples):
    """Peaks over a run: RSS, VRAM and the lowest free memory seen."""
    rss = [item["rss_mb"] for item in samples] or [0.0]
    vram = [item["vram_mb"] for item in samples if item.get("vram_mb") is not None]
    low = min((item["available_mb"] for item in samples), default=0.0)
    return {"samples": len(samples), "peak_rss_mb": round(max(rss), 1),
            "peak_vram_mb": round(max(vram), 1) if vram else None,
            "min_available_mb": round(low, 1)}
