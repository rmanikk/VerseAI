"""Install and verify the documented CTC assets."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, snapshot_download

from app.services.synchronization import ctc_aligner as ctc


def install(repo, filename, destination):
    info = HfApi().model_info(repo, files_metadata=True)
    entry = next(item for item in info.siblings if item.rfilename == filename)

    def verify(path):
        if path.stat().st_size != entry.size:
            raise ValueError(f"Unexpected size for {path}")
        data = path.read_bytes()
        if entry.lfs:
            valid = hashlib.sha256(data).hexdigest() == entry.lfs.sha256
        else:
            header = f"blob {len(data)}\0".encode()
            valid = hashlib.sha1(header + data).hexdigest() == entry.blob_id
        if not valid:
            raise ValueError(f"Checksum mismatch for {path}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with TemporaryDirectory(dir=destination.parent) as folder:
            snapshot_download(repo_id=repo, revision=info.sha, local_dir=folder,
                              allow_patterns=[filename])
            source = Path(folder) / filename
            verify(source)
            source.replace(destination)
    verify(destination)
    print(f"Verified {destination} ({entry.size} bytes, {repo}@{info.sha})")


if __name__ == "__main__":
    install("clairemcw/omnilingual-asr-300M-ctc-v2-int8", "tokens.txt", ctc.TOKENS_PATH)
    install("clairemcw/mimia-student-aligner", "student-s6-r4fix.int8.onnx", ctc.MODEL_PATH)
    print(len(ctc._load_vocab()), "tokens", ctc._load_session().get_outputs()[0].shape)
