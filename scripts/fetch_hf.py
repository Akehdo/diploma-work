"""Download gated Hugging Face repositories with the standard library only.

python scripts/fetch_hf.py TOKEN_FILE KIND REPO REVISION DEST [SKIP ...]

KIND is "datasets" or "models". Files are checked against the published
SHA-256, unfinished ones are resumed, finished ones are skipped.
"""

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "https://huggingface.co"


def request(url: str, token: str, start: int = 0):
    req = urllib.request.Request(url)
    # Unredirected: the token must not travel on to the storage host.
    req.add_unredirected_header("Authorization", f"Bearer {token}")
    if start:
        req.add_header("Range", f"bytes={start}-")
    return urllib.request.urlopen(req, timeout=60)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, token: str, target: Path, size: int, digest: str | None) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(20):
        start = part.stat().st_size if part.exists() else 0
        if start > size:
            part.unlink()
            start = 0
        try:
            if start < size or size == 0:
                with request(url, token, start) as r:
                    with part.open("ab" if start and r.status == 206 else "wb") as f:
                        while chunk := r.read(1 << 20):
                            f.write(chunk)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
            time.sleep(min(60, 2**attempt))
            continue
        except OSError:
            time.sleep(min(60, 2**attempt))
            continue
        if part.stat().st_size != size:
            continue
        if digest and sha256(part) != digest:
            part.unlink()
            continue
        part.rename(target)
        return
    raise RuntimeError(f"gave up on {target.name}")


def main() -> None:
    token_file, kind, repo, revision, dest, *skip = sys.argv[1:]
    token = Path(token_file).read_text().strip()
    with request(f"{HOST}/api/{kind}/{repo}/revision/{revision}?blobs=true", token) as r:
        files = [f for f in json.load(r)["siblings"] if f["rfilename"] not in skip]
    prefix = "datasets/" if kind == "datasets" else ""
    total, done = sum(f["size"] for f in files), 0

    def job(f: dict) -> int:
        url = f"{HOST}/{prefix}{repo}/resolve/{revision}/{f['rfilename']}"
        digest = (f.get("lfs") or {}).get("sha256")
        fetch(url, token, Path(dest) / f["rfilename"], f["size"], digest)
        return f["size"]

    with ThreadPoolExecutor(8) as pool:
        for i, size in enumerate(pool.map(job, files), 1):
            done += size
            print(f"{repo} {i}/{len(files)} {done / 1e9:.2f}/{total / 1e9:.2f} GB", flush=True)
    print(f"{repo} complete", flush=True)


if __name__ == "__main__":
    main()
