#!/usr/bin/env python3
"""Install the pinned Whisper Turbo Q5 release (worker, libs, headers, GGML model).

The release contains a release.json manifest with per-file sizes and sha256.
Only the files for the requested JetPack line, shared headers, LoRAs, and Q5
model are downloaded; runtime symlinks are created from the versioned SO names.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_BASE = ("https://www.modelscope.cn/models/"
                "Flame4pd/asr-whisper-large-v3-turbo-q5-v1/resolve")
MANIFEST_PATH = Path("/tmp/whisper-turbo-release.json")
REQUIRED_JP5_CUDA_PREFIXES = ("cuda-compat-", "cuda-cudart-", "libcublas-")


def _open_url(url: str, direct: bool = False):
    request = urllib.request.Request(url, headers={"User-Agent": "phanthymotus-asr-installer"})
    if direct:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request, timeout=120)
    return urllib.request.urlopen(request, timeout=120)


def fetch(url: str, destination: Path, size: int | None = None,
          sha256: str | None = None, retries: int = 4, direct: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if size is not None and sha256 and destination.is_file() and destination.stat().st_size == size:
        digest = hashlib.sha256()
        with destination.open("rb") as existing:
            for block in iter(lambda: existing.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() == sha256:
            print(f"[whisper-turbo] reusing verified {destination.name}", flush=True)
            return
    temporary = destination.with_name(destination.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            digest = hashlib.sha256()
            written = 0
            with _open_url(url, direct=direct) as response, temporary.open("wb") as output:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    output.write(block)
                    digest.update(block)
                    written += len(block)
                    if size and written % (64 << 20) < (1 << 20):
                        print(f"[whisper-turbo] {destination.name}: {written}/{size}", flush=True)
            if size is not None and written != size:
                raise RuntimeError(f"size mismatch for {url}: {written} != {size}")
            if sha256 is not None and digest.hexdigest() != sha256:
                raise RuntimeError(f"sha256 mismatch for {url}")
            temporary.replace(destination)
            return
        except Exception as error:
            temporary.unlink(missing_ok=True)
            if attempt == retries:
                raise
            print(f"[whisper-turbo] retry {attempt}/{retries} {url}: {error}", flush=True)
            time.sleep(2 * attempt)


def make_symlinks(lib_dir: Path) -> None:
    for real in sorted(lib_dir.glob("*.so.*.*")):
        name = real.name
        major = name.split(".so.", 1)[1].split(".", 1)[0]
        for link in (f"{name.split('.so.', 1)[0]}.so.{major}", f"{name.split('.so.', 1)[0]}.so"):
            path = lib_dir / link
            path.unlink(missing_ok=True)
            path.symlink_to(real.name)


def _is_direct_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local
    except ValueError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=DEFAULT_BASE)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--manifest-sha256", default="")
    parser.add_argument("--jp", required=True, choices=["61", "511"])
    parser.add_argument("--destination", default="/opt/whisper-turbo")
    parser.add_argument("--model", default="/opt/asr-models/turbo/model.bin")
    args = parser.parse_args()

    base = args.base_url.rstrip("/") + "/" + urllib.parse.quote(args.revision)
    manifest_url = base + "/release.json"
    print(f"[whisper-turbo] release base {base} (direct={_is_direct_url(manifest_url)})", flush=True)
    manifest_path = MANIFEST_PATH
    fetch(
        manifest_url,
        manifest_path,
        sha256=args.manifest_sha256 or None,
        direct=_is_direct_url(manifest_url),
    )
    manifest = json.loads(manifest_path.read_text())
    packages = manifest.get("cuda_runtime_packages", {}).get(f"jp{args.jp}", [])
    if args.jp == "511":
        names = [str(p.get("filename", "")) for p in packages if isinstance(p, dict)]
        missing = [pfx for pfx in REQUIRED_JP5_CUDA_PREFIXES if not any(n.startswith(pfx) for n in names)]
        if missing:
            raise RuntimeError(
                "release manifest is missing required cuda_runtime_packages.jp511 entries: "
                + ", ".join(missing)
            )
    files = {item["path"]: item for item in manifest["files"]}

    destination = Path(args.destination)
    wanted = [path for path in files if path.startswith(f"jp{args.jp}/")]
    wanted += sorted(path for path in files if path.startswith("include/"))
    wanted.append("model/ggml-large-v3-turbo-q5_0.bin")
    wanted += sorted(path for path in files if path.startswith("lora/"))
    for relative in wanted:
        item = files.get(relative)
        if item is None:
            raise RuntimeError(f"release has no {relative}")
        if relative.startswith(f"jp{args.jp}/"):
            target = destination / relative.split("/", 1)[1]
        elif relative.startswith("include/"):
            target = destination / relative
        elif relative.startswith("lora/"):
            target = Path(args.model).parent / "lora" / relative.split("/", 1)[1]
        else:
            target = Path(args.model)
        print(f"[whisper-turbo] {relative} -> {target}", flush=True)
        file_url = base + "/" + urllib.parse.quote(relative)
        fetch(file_url, target, item["size"], item["sha256"], direct=_is_direct_url(file_url))
        if relative.startswith(f"jp{args.jp}/bin/"):
            target.chmod(0o755)
    make_symlinks(destination / "lib")
    # JP5's worker-private CUDA runtime enables lazy module loading without
    # replacing the image's CUDA libraries used by other plugins.
    for package in packages:
        archive = Path("/tmp/whisper-cuda-runtime") / package["filename"]
        pkg_url = package["url"]
        fetch(pkg_url, archive, package["size"], package["sha256"], direct=_is_direct_url(pkg_url))
        subprocess.run(["dpkg-deb", "-x", str(archive),
                        str(destination / "cuda-runtime")], check=True)
        archive.unlink()
    print("[whisper-turbo] installed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
