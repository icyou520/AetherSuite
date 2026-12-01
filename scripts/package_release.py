#!/usr/bin/env python3
"""Packages precompiled shaders & native kernels separately from pure source for GitHub Releases."""

import hashlib
import os
import stat
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREBUILT = os.path.join(ROOT, "prebuilt", "macos-arm64")
DIST = os.path.join(ROOT, "prebuilt", "dist")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zip_dir(src_dir: str, out_zip: str, arc_prefix: str) -> None:
    os.makedirs(os.path.dirname(out_zip), exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, dirs, files in os.walk(src_dir):
            dirs.sort()
            files.sort()
            for fname in files:
                full = os.path.join(root, fname)
                rel = os.path.join(arc_prefix, os.path.relpath(full, src_dir))
                st = os.lstat(full)
                zi = zipfile.ZipInfo.from_file(full, rel)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.create_system = 3
                zi.external_attr = (st.st_mode & 0xFFFF) << 16
                with open(full, "rb") as f:
                    zf.writestr(zi, f.read())


def main() -> None:
    ver = sys.argv[1] if len(sys.argv) > 1 else "v1.0.0"
    if not os.path.isdir(PREBUILT):
        raise SystemExit("Run ./scripts/build_native_macos.sh first.")
    out_zip = os.path.join(DIST, f"Aether_Suite_{ver}_Precompiled_Shaders_and_Kernels_macOS_arm64.zip")
    zip_dir(PREBUILT, out_zip, f"Aether_Suite_{ver}_Precompiled_Shaders_and_Kernels_macOS_arm64")
    print(f"Wrote {out_zip} ({os.path.getsize(out_zip)/1024:.1f} KB)  sha256={sha256_file(out_zip)}")


if __name__ == "__main__":
    main()
