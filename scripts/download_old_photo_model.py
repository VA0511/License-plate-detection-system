"""Fetch only the pretrained inference weights of the old-photo restoration model.

The release file global_checkpoints.zip is 2 GB, mostly training state (optimizers,
discriminators). This script reads the zip over HTTP range requests and extracts only the files
inference needs, keeps just the network weights, stores them as float16 in
weights/restoration/old_photo_model/ and writes a manifest. By default it fetches the scratch
model the dashboard uses (detection + restoration: ~690 MB transferred, ~220 MB on disk) and the
face model (face_checkpoints.zip: only the 256 px generator, ~340 MB transferred, ~170 MB on disk,
plus dlib's 68-point landmark model from dlib.net, ~64 MB transferred, ~100 MB on disk); the model
for photos without scratches is optional (--with-quality, ~140 MB more), the face model can be
skipped (--no-face). Nothing else from the releases is downloaded. Code and weights: MIT License
(src/restoration/old_photo_model/LICENSE); the landmark model: see dlib.net (trained on iBUG 300-W).

Examples:
    python scripts/download_old_photo_model.py                 # scratch + face model (what the dashboard uses)
    python scripts/download_old_photo_model.py --with-quality  # also the no-scratch model
    python scripts/download_old_photo_model.py --only detection   # one missing file (~410 MB transferred)
    python scripts/download_old_photo_model.py --from-dir <folder with checkpoints/...>   # convert only
"""

import argparse
import bz2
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

from src.restoration.old_photo_model import LANDMARK_FILE, QUALITY_KEYS, SCRATCH_KEYS, WEIGHT_FILES  # noqa: E402

RELEASE_URL = ("https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/"
               "global_checkpoints.zip")
FACE_RELEASE_URL = ("https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/"
                    "face_checkpoints.zip")
LANDMARK_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
FACE_KEYS = ("face",)
MEMBERS = {  # our key -> path inside the release zip
    "vae_a": "checkpoints/restoration/VAE_A_quality/latest_net_G.pth",
    "vae_b_quality": "checkpoints/restoration/VAE_B_quality/latest_net_G.pth",
    "mapping_quality": "checkpoints/restoration/mapping_quality/latest_net_mapping_net.pth",
    "vae_b_scratch": "checkpoints/restoration/VAE_B_scratch/latest_net_G.pth",
    "mapping_scratch": "checkpoints/restoration/mapping_Patch_Attention/latest_net_mapping_net.pth",
    "detection": "checkpoints/detection/FT_Epoch_latest.pt",
    "face": "checkpoints/Setting_9_epoch_100/latest_net_G.pth",  # in face_checkpoints.zip
}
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


def download(keys, target: Path, url: str = RELEASE_URL) -> None:
    if not keys:
        return
    remote = HttpRangeFile(url)
    with zipfile.ZipFile(io.BufferedReader(remote, CHUNK)) as archive:
        for key in keys:
            info = archive.getinfo(MEMBERS[key])
            print(f"  {MEMBERS[key]} ({info.compress_size / 1e6:.0f} MB)...", flush=True)
            destination = target / MEMBERS[key]
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, destination.open("wb") as sink:
                shutil.copyfileobj(source, sink, CHUNK)
    print(f"Transferred {remote.transferred / 1e6:.0f} MB of the {remote.size / 1e6:.0f} MB release file.")


def download_landmarks(output_dir: Path) -> dict:
    """dlib's 68-point landmark model (bz2 from dlib.net), decompressed into ``output_dir``.

    dlib.net often drops long transfers, so the file is fetched in short range requests
    (HttpRangeFile retries each one) and decompressed as it arrives."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / LANDMARK_FILE
    partial = path.with_suffix(".part")
    print(f"  {LANDMARK_URL}...", flush=True)
    remote = HttpRangeFile(LANDMARK_URL)
    decompressor = bz2.BZ2Decompressor()
    with partial.open("wb") as sink:
        while piece := remote.read(CHUNK):
            sink.write(decompressor.decompress(piece))
    if not decompressor.eof or remote.transferred != remote.size:
        partial.unlink(missing_ok=True)
        raise OSError(f"incomplete download of {LANDMARK_URL} ({remote.transferred} of {remote.size} bytes)")
    partial.replace(path)
    print(f"  saved {path.name} ({path.stat().st_size / 1e6:.0f} MB)")
    return {LANDMARK_FILE: {"source": LANDMARK_URL, "bytes": path.stat().st_size,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}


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
    parser.add_argument("--no-face", action="store_true", help="Skip the face model (stage 3/4) and dlib's landmarks")
    parser.add_argument("--from-dir", type=Path, help="Convert files already extracted here (no download)")
    parser.add_argument("--only", nargs="+", choices=list(MEMBERS),
                        help="Fetch only these files, e.g. --only detection (others are kept as they are)")
    args = parser.parse_args()

    keys = args.only or [k for k in MEMBERS if k in SCRATCH_KEYS or (args.with_quality and k in QUALITY_KEYS)
                         or (not args.no_face and k in FACE_KEYS)]
    if args.from_dir:
        entries = convert(args.from_dir, keys, args.output)
    else:
        with tempfile.TemporaryDirectory() as temp:
            print("Downloading only the inference files from the release zips:")
            download([k for k in keys if k not in FACE_KEYS], Path(temp))
            download([k for k in keys if k in FACE_KEYS], Path(temp), FACE_RELEASE_URL)
            print("Converting (network weights only, float16):")
            entries = convert(Path(temp), keys, args.output)
        if any(k in FACE_KEYS for k in keys):
            entries.update(download_landmarks(args.output))
    manifest = args.output / "manifest.json"
    previous = json.loads(manifest.read_text(encoding="utf-8-sig")).get("files", {}) if manifest.is_file() else {}
    manifest.write_text(json.dumps({
        "model": "old-photo restoration: scratch U-Net, restoration network, face enhancement (stages 1-4)",
        "source": [RELEASE_URL, FACE_RELEASE_URL, LANDMARK_URL],
        "license": "MIT, Copyright (c) Microsoft Corporation; landmark model: see dlib.net",
        "files": {**previous, **entries},
    }, indent=2), encoding="utf-8")
    print(f"Done: {args.output}")


if __name__ == "__main__":
    main()
