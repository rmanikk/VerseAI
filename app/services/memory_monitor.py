"""Stage diagnostics without requiring an additional monitoring package."""

import ctypes
import logging
import os
import sys
import threading
import time

from app.core.config import settings

log = logging.getLogger(__name__)
MIB = 1024 * 1024


def memory_snapshot():
    """Return bytes when available. RSS describes this process, excluding FFmpeg."""
    rss = available = peak = None
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                        "PagefileUsage", "PeakPagefileUsage",
                    )
                ]

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                    (name, ctypes.c_ulonglong) for name in (
                        "total_phys", "avail_phys", "total_page", "avail_page",
                        "total_virtual", "avail_virtual", "avail_extended",
                    )
                ]

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                rss, peak = counters.WorkingSetSize, counters.PeakWorkingSetSize
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
                available = status.avail_phys
        elif sys.platform.startswith("linux"):
            with open("/proc/self/status", encoding="ascii") as stream:
                values = dict(line.split(":", 1) for line in stream if ":" in line)
            rss = int(values["VmRSS"].split()[0]) * 1024
            peak = int(values["VmHWM"].split()[0]) * 1024
            with open("/proc/meminfo", encoding="ascii") as stream:
                values = dict(line.split(":", 1) for line in stream if ":" in line)
            available = int(values["MemAvailable"].split()[0]) * 1024
    except (OSError, ValueError, KeyError, AttributeError):
        log.debug("Memory measurements unavailable", exc_info=True)
    return {"rss_bytes": rss, "available_bytes": available, "process_peak_rss_bytes": peak}


class MemoryPressureError(RuntimeError):
    code = "MEMORY_PRESSURE"


def check_memory():
    available = memory_snapshot()["available_bytes"]
    threshold = max(0, settings.min_available_memory_mb) * MIB
    if available is not None and available < threshold:
        raise MemoryPressureError("Available system memory is below the configured processing threshold.")


class StageMonitor:
    """Sample process RSS while stages run and retain timings for the result."""

    def __init__(self):
        self.stages = []
        self.stage = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True, name="verseai-memory")

    def _sample(self):
        while not self.stop_event.wait(0.5):
            with self.lock:
                self._observe(memory_snapshot())

    def _observe(self, snapshot):
        if self.stage:
            rss = snapshot["rss_bytes"]
            if rss is not None:
                self.stage["sampled_peak_rss_bytes"] = max(self.stage["sampled_peak_rss_bytes"] or 0, rss)

    def _finish(self):
        if not self.stage:
            return
        after = memory_snapshot()
        self._observe(after)
        self.stage["after"] = after
        self.stage["duration_seconds"] = round(time.monotonic() - self.started, 3)
        self.stages.append(self.stage)
        log.info("Processing stage %s", self.stage)
        self.stage = None

    def mark(self, name):
        with self.lock:
            self._finish()
            before = memory_snapshot()
            self.stage = {"name": name, "before": before, "sampled_peak_rss_bytes": before["rss_bytes"]}
            self.started = time.monotonic()

    def __enter__(self):
        self.mark("audio_validation")
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stop_event.set()
        self.thread.join()
        with self.lock:
            self._finish()
