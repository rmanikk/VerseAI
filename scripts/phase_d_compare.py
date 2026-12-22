"""Compare cached decoding and timings for the common 20–40 second interval."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.phase_d_replay import OUT, replay


def compare():
    original = replay("cpu1", excerpt=True)
    for label in ["cpu2", "cpu4", "extended", "arena", "wide", "narrow"]:
        current = replay(label, excerpt=True)
        shifts = []
        flips = 0
        for left, right in zip(original,current,strict=True):
            assert left["text"] == right["text"]
            if left["timestamp_assigned"] != right["timestamp_assigned"]:
                flips += 1
            elif left["timestamp_assigned"]:
                shifts.extend(round(1000*abs(left[k]-right[k])) for k in ("start_seconds","end_seconds"))
        print(label, "acceptance changes", flips, "shifted boundaries", np.count_nonzero(shifts),
              "max shift (ms)", max(shifts,default=None))
    with TemporaryDirectory(dir=OUT) as tmp:
        edited = Path(tmp)/"test.txt"
        edited.write_text(" ".join(w["text"] for w in original[1:]),encoding="utf8")
        changed = replay("cpu4",lyrics=edited,excerpt=True)
        assert len(changed) == len(original)-1


if __name__ == "__main__":
    compare()
