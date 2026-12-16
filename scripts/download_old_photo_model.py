"""Fetch only the pretrained inference weights of Microsoft's "Bringing Old Photos Back to Life".

The release file global_checkpoints.zip is 2 GB, mostly training state (optimizers,
discriminators). This script reads the zip over HTTP range requests and extracts only the files
inference needs, keeps just the network weights, stores them as float16 in
weights/restoration/old_photo_model/ and writes a manifest. By default it fetches the scratch
model the dashboard uses (detection + restoration: ~690 MB transferred, ~220 MB on disk); the
model for photos without scratches is optional (--with-quality, ~140 MB more).
Nothing else from the original repository is downloaded. Code and weights: MIT License,
Copyright (c) Microsoft Corporation (src/restoration/old_photo_model/LICENSE).

Examples:
    python scripts/download_old_photo_model.py                 # scratch model (what the dashboard uses)
    python scripts/download_old_photo_model.py --with-quality  # also the no-scratch model
    python scripts/download_old_photo_model.py --only detection   # one missing file (~410 MB transferred)
    python scripts/download_old_photo_model.py --from-dir <folder with checkpoints/...>   # convert only
"""

import argparse
import hashlib
import http.client
import io
import json
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.restoration.old_photo_model import WEIGHT_FILES  # noqa: E402

RELEASE_URL = ("https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/"
               "global_checkpoints.zip")
MEMBERS = {  # our key -> path inside the release zip
    "vae_a": "checkpoints/restoration/VAE_A_quality/latest_net_G.pth",
    "vae_b_quality": "checkpoints/restoration/VAE_B_quality/latest_net_G.pth",
    "mapping_quality": "checkpoints/restoration/mapping_quality/latest_net_mapping_net.pth",
    "vae_b_scratch": "checkpoints/restoration/VAE_B_scratch/latest_net_G.pth",
    "mapping_scratch": "checkpoints/restoration/mapping_Patch_Attention/latest_net_mapping_net.pth",
    "detection": "checkpoints/detection/FT_Epoch_latest.pt",
}
SCRATCH_KEYS = ("vae_a", "vae_b_scratch", "mapping_scratch", "detection")
QUALITY_KEYS = ("vae_a", "vae_b_quality", "mapping_quality")
USER_AGENT = "old-photo-restoration-downloader"
CHUNK = 1 << 20          # bytes per range request: short requests, so a stalled one is retried quickly
CHUNK_DEADLINE = 90      # s; a request slower than this is abandoned and retried
RETRIES = 8
PROGRESS_EVERY = 25e6    # bytes


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file (HTTP range requests), enough for zipfile.

    Each request fetches at most CHUNK bytes and is retried (with a freshly resolved link: GitHub's
    signed download links expire) when it fails or crawls.
    """

    def __init__(self, url: str):
        self.release_url = url
        self.url, self.size = self._resolve()
        self.position = 0
        self.transferred = 0
        self._next_report = PROGRESS_EVERY

    def _resolve(self):
        request = urllib.request.Request(self.release_url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.geturl(), int(response.headers["Content-Length"])

    def _fetch(self, start: int, end: int) -> bytes:
        for attempt in range(RETRIES):
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}",
                                                                    "User-Agent": USER_AGENT})
                started, parts = time.monotonic(), []
                with urllib.request.urlopen(request, timeout=30) as response:
                    while piece := response.read(64 << 10):
                        parts.append(piece)
                        if time.monotonic() - started > CHUNK_DEADLINE:
                            raise TimeoutError(f"request slower than {CHUNK_DEADLINE} s")
                data = b"".join(parts)
                if len(data) != end - start + 1:
                    raise OSError(f"got {len(data)} of {end - start + 1} bytes")
                return data
            except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
                if attempt == RETRIES - 1:
                    raise
                print(f"    retrying ({error})", flush=True)
                time.sleep(min(2 ** attempt, 30))
                try:
                    self.url, _ = self._resolve()
                except (urllib.error.URLError, OSError):
                    pass
        raise AssertionError("unreachable")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer):
        if self.position >= self.size or len(buffer) == 0:
            return 0
        end = min(self.position + min(len(buffer), CHUNK), self.size) - 1
        data = self._fetch(self.position, end)
        buffer[: len(data)] = data
        self.position += len(data)
        self.transferred += len(data)
        if self.transferred >= self._next_report:
            print(f"    {self.transferred / 1e6:.0f} MB transferred", flush=True)
            self._next_report += PROGRESS_EVERY
        return len(data)


def download(keys, target: Path) -> None:
    remote = HttpRangeFile(RELEASE_URL)
    with zipfile.ZipFile(io.BufferedReader(remote, CHUNK)) as archive:
        for key in keys:
            info = archive.getinfo(MEMBERS[key])
            print(f"  {MEMBERS[key]} ({info.compress_size / 1e6:.0f} MB)...", flush=True)
            destination = target / MEMBERS[key]
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, destination.open("wb") as sink:
                shutil.copyfileobj(source, sink, CHUNK)
    print(f"Transferred {remote.transferred / 1e6:.0f} MB of the {remote.size / 1e6:.0f} MB release file.")


def convert(source_dir: Path, keys, output_dir: Path) -> dict:
    """Keep only network weights, as float16; returns the manifest entries."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for key in keys:
        state = torch.load(source_dir / MEMBERS[key], map_location="cpu", weights_only=True)  # tensors only, no pickled code
        if key == "detection":
            state = state["model_state"]  # the checkpoint also holds the optimizer state
        state = {name: (value.half() if value.is_floating_point() else value) for name, value in state.items()}
        path = output_dir / WEIGHT_FILES[key]
        torch.save(state, path)
        entries[WEIGHT_FILES[key]] = {"source": MEMBERS[key], "bytes": path.stat().st_size,
                                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(f"  saved {path.relative_to(ROOT_DIR) if path.is_relative_to(ROOT_DIR) else path} "
              f"({path.stat().st_size / 1e6:.0f} MB)")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "weights" / "restoration" / "old_photo_model")
    parser.add_argument("--with-quality", action="store_true",
                        help="Also the optional model for photos without scratches")
    parser.add_argument("--from-dir", type=Path, help="Convert files already extracted here (no download)")
    parser.add_argument("--only", nargs="+", choices=list(MEMBERS),
                        help="Fetch only these files, e.g. --only detection (others are kept as they are)")
    args = parser.parse_args()

    keys = args.only or [k for k in MEMBERS if k in SCRATCH_KEYS or (args.with_quality and k in QUALITY_KEYS)]
    if args.from_dir:
        entries = convert(args.from_dir, keys, args.output)
    else:
        with tempfile.TemporaryDirectory() as temp:
            print("Downloading only the inference files from the release zip:")
            download(keys, Path(temp))
            print("Converting (network weights only, float16):")
            entries = convert(Path(temp), keys, args.output)
    manifest = args.output / "manifest.json"
    previous = json.loads(manifest.read_text(encoding="utf-8")).get("files", {}) if manifest.is_file() else {}
    manifest.write_text(json.dumps({
        "model": "Bringing Old Photos Back to Life (Wan et al., CVPR 2020), stages 1-2",
        "source": RELEASE_URL, "license": "MIT, Copyright (c) Microsoft Corporation",
        "files": {**previous, **entries},
    }, indent=2), encoding="utf-8")
    print(f"Done: {args.output}")


if __name__ == "__main__":
    main()
