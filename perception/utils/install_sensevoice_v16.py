#!/usr/bin/env python3
"""Download and SHA-256 verify SenseVoice-Small INT8 ONNX release files directly."""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path


def fetch(url: str, dst: Path, size: int | None = None, sha256: str | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={"User-Agent": "phanthymotus-sensevoice-installer"})
    h, written = hashlib.sha256(), 0
    tmp = dst.with_name(dst.name + ".part")
    with opener.open(req, timeout=180) as resp, tmp.open("wb") as out:
        while True:
            blk = resp.read(1 << 20)
            if not blk:
                break
            out.write(blk)
            h.update(blk)
            written += len(blk)
    if size is not None and written != size:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"size mismatch for {url}: {written} != {size}")
    if sha256 and h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"sha256 mismatch for {url}")
    tmp.replace(dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--manifest-sha256", required=True)
    ap.add_argument("--destination", default="/opt/asr-models/sensevoice")
    args = ap.parse_args()

    base = args.base_url.rstrip("/") + "/" + urllib.parse.quote(args.revision)
    mp = Path("/tmp/sensevoice-release.json")
    fetch(base + "/release.json", mp, sha256=args.manifest_sha256)
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    files = {item["path"]: item for item in manifest["files"]}
    dst = Path(args.destination)
    for fn in ("model.int8.onnx", "tokens.txt"):
        item = files[fn]
        print(f"[sensevoice-v16] {fn} ({item['size']} B) -> {dst / fn}", flush=True)
        fetch(base + "/" + urllib.parse.quote(fn), dst / fn, item["size"], item["sha256"])
    mp.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
