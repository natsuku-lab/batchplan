#!/usr/bin/env python3
"""Fetch dyna robotics' Taku (Apache 2.0) for the Rerun demos. Run scripts/fetch_taku.py."""

import hashlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
SOURCE = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/dyna_taku"


def fetch(folder: Path) -> None:
    def download(entry: str) -> None:
        digest, name = entry.split("  ")
        path = folder / name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(
                    f"Local changes in {path}. Move the file aside to download a clean copy."
                )
            return
        for attempt in range(4):
            try:
                with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=60) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise OSError(f"Checksum mismatch for {name}")
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    entries = Path(__file__).with_name("taku.sha256").read_text().splitlines()
    with ThreadPoolExecutor(8) as pool:
        for _ in pool.map(download, entries):
            pass


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "data" / "dyna_taku"
    fetch(folder)
    print(f"Taku model and meshes in {folder} (Apache 2.0, see LICENSE)")
