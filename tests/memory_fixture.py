"""Give pipeline behavior tests deterministic capacity regardless of host load."""

from unittest.mock import patch

from app.services.memory_monitor import MIB


def ample_memory(test):
    return patch("app.services.memory_monitor.memory_snapshot",
                 new=lambda: dict(available_bytes=4096 * MIB, rss_bytes=0,
                                  process_peak_rss_bytes=0))(test)
