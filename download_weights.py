"""Fetch and verify published weight ZIPs. Requires only the Python standard library."""
import argparse
import hashlib
import http.client
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request

BASE = "https://github.com/GNNUCV/TFI-Adapter/releases/download"
# Filename, version, size in bytes, SHA-256 of the reconstructed ZIP.
ARCHIVES = {
    "tfi": ("TFI-Adapter-weights-v0.1.0.zip", "v0.1.0", 89453536,
            "98cf357f8d7ee8daedb4a1bcb0c63392bcabdac45b7e219369dd7055b7b19996"),
    "spa": ("SPA-weights-v0.2.0.zip", "v0.2.0", 93242373,
            "12987ac9018d7035edc24048be7c66f6c7026f7374e413c9ce45658f9ffca378"),
    "loaa": ("LoAA-weights-v0.2.0.zip", "v0.2.0", 1216971746,
             "49dcaf219ccac1a4fd90dcdf6f3de5849c6063013d10ce4c5c4bb42c72f78d50"),
}
LOAA_PARTS = (
    (62914560, "3fa1876c89b5bd31f29d1b86bc2132a813b2aeecc3a11de76362196459b391b3"),
    (62914560, "0f5e80064f28e52de504b87bedd8ed33273d1884303cc4876bf47d8a6594879a"),
    (62914560, "6d91a45a6359c2796f41fea59db7c634e663b3a27b92dde65d27037172ed0337"),
    (62914560, "bff399a5f1278f00785c46e39d1cf823b56c266efd7fc4347fb89317c6c39a8e"),
    (62914560, "86fee23fe6307731675be583a2c2fa7f1e6dc895b4989c40618d210636b0e234"),
    (62914560, "df09e1ba531dff751d96db08a5036895c78c03fe279da8912e9ba039380de5a2"),
    (62914560, "c76011e3fa3e2d5bde40fb981a83375de278f9f17a8090d0820ecaa9cff06300"),
    (62914560, "20590c6366987134002172673d69e196d3fb1a441ff905e6f628b4eae2cb5326"),
    (62914560, "46d086b0b2dc046448ffa1fa18fd06ad5fe99bdefce632f5c3d2a82d0e6e640a"),
    (62914560, "3f3eb132e0a318d2277ea45023a3e7d2d9a7a7285da71c2d5acae0994e468429"),
    (62914560, "b5b835fdbb7f1b802a0cb11060931864fffeaa03e5efbfce03e3cba1e3961b06"),
    (62914560, "3513394903f51bc591dabc2ec4db8851b213fe7e68e67e80b60f6a7e726f326c"),
    (62914560, "74f25f3547209b6a0399c42706f835edc5d2f552a475ce4d21d2618c1271e5b4"),
    (62914560, "e52e39ed0b4fe60a161f6e0c38e33d0872bd37fd4b33b370268a8430a79e9f5c"),
    (62914560, "767e27bbb3b765480f732ee11a08dda3c986909209ee9626c6b0691343369dea"),
    (62914560, "1b1f62293a474b6d499db5daaf36a800aa481bbea7c0fe8d8a5149c57bfc4ae6"),
    (62914560, "4ff4cbde2053a28c6ecbd7cd791015defa781d141528eb1876f7dd1ff092f7ca"),
    (62914560, "d55ed7c6654e9a947c473d4ec034a79ba1652a754268ca07a345822b09c8fad9"),
    (62914560, "a613cf466f8db2992629300162b3fff7f66583675eebccf233d592cabb1815c3"),
    (21595106, "0719ffa98bce5ea664e45ae4729ef9d3b3bea8be7d199391b2cdaae729bf11c7"),
)


def matches(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == digest


def get(url, path, size, digest):
    if matches(path, size, digest):
        return
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Unexpected file at {path}. Move it or use another --out directory.")
    for attempt in range(5):
        try:
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                temp = Path(tmp) / path.name
                req = urllib.request.Request(url, headers={"User-Agent": "TFI-Adapter-weight-download"})
                with urllib.request.urlopen(req, timeout=120) as src, temp.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                if not matches(temp, size, digest):
                    raise OSError("Incomplete download or SHA-256 mismatch")
                if path.exists():
                    raise FileExistsError(path)
                temp.replace(path)
                return
        except FileExistsError:
            raise
        except (OSError, EOFError, http.client.HTTPException) as error:
            if attempt == 4:
                raise RuntimeError(f"Could not fetch {path.name}. Retry to reuse verified parts.") from error
            print(f"Retrying {path.name} ({type(error).__name__})", flush=True)
            time.sleep(2 ** attempt)


def download(method, out):
    name, tag, size, digest = ARCHIVES[method]
    out.mkdir(parents=True, exist_ok=True)
    archive = out / name
    url = f"{BASE}/{tag}/{name}"
    if archive.exists() or archive.is_symlink():
        if not matches(archive, size, digest):
            raise FileExistsError(f"Unexpected archive at {archive}. Move it or use another --out directory.")
    elif method == "loaa":
        parts = []
        for i, (part_size, part_digest) in enumerate(LOAA_PARTS, 1):
            part = out / f"{name}.{i:03d}"
            get(f"{url}.{i:03d}", part, part_size, part_digest)
            parts.append(part)
            print(f"Verified LoAA part {i}/{len(LOAA_PARTS)}", flush=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            temp = Path(tmp) / name
            with temp.open("xb") as dst:
                for part in parts:
                    with part.open("rb") as src:
                        shutil.copyfileobj(src, dst, length=1 << 20)
            if not matches(temp, size, digest):
                raise RuntimeError("LoAA ZIP digest mismatch")
            if archive.exists():
                raise FileExistsError(archive)
            temp.replace(archive)
    else:
        get(url, archive, size, digest)
    print(f"SHA-256 verified  {archive}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", choices=ARCHIVES, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    for name in args.methods:
        download(name, args.out)
