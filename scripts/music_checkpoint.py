"""Explicit installation only. Worker inference uses the shared offline module."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from app.services.synchronization.music import (
    REPO, REV, ROOT, MODEL, HASHES, verified, features, validate_frontend,
)


def install():
    from huggingface_hub import hf_hub_download
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in HASHES:
        if name == MODEL:
            validate_frontend()
        if not (ROOT / name).exists():
            with TemporaryDirectory(dir=ROOT) as tmp:
                hf_hub_download(REPO, name, revision=REV, local_dir=tmp, token=False)
                os.link(verified(name, Path(tmp)), ROOT / name)
        print(verified(name), flush=True)


if __name__ == "__main__":
    install()
