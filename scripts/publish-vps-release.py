#!/usr/bin/env python3
"""Stage an inFAMOUSreborn release bundle + delta source tree + manifest.json for uwucammie.com.

Produces inside --out-dir:
  manifest.json
  inFamous.Setup.exe                     (if present in --assets-dir)
  inFAMOUSreborn-<ver>-win64.zip         (if present in --assets-dir)
  inFamous-Setup-linux-x64               (if present in --assets-dir)
  inFAMOUSreborn-<ver>-linux-x64.tar.gz  (if present in --assets-dir)
  releases/<ver>/tree.json               (git-blob SHA-1 + size per file)
  releases/<ver>/files/<relpath>         (exact file payloads for delta updates)

Releases are served from https://www.uwucammie.com/infamous/downloads/ (not GitHub Releases).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import shutil


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def stage_asset(assets_dir: pathlib.Path, out_dir: pathlib.Path, name: str, base_url: str) -> dict | None:
    src = assets_dir / name
    if not src.is_file():
        return None
    dst = out_dir / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return {
        "url": f"{base_url.rstrip('/')}/{name}",
        "sha256": sha256_file(dst),
        "size": dst.stat().st_size,
    }


def build_source_tree(export_dir: pathlib.Path, out_dir: pathlib.Path, ver: str, commit: str, base_url: str) -> dict:
    rel_root = out_dir / "releases" / ver
    files_root = rel_root / "files"
    if rel_root.exists():
        shutil.rmtree(rel_root)
    files_root.mkdir(parents=True, exist_ok=True)

    tree = []
    for p in sorted(export_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(export_dir).as_posix()
        low = rel.lower()
        if low.startswith("blood/") or low.startswith(".blood/") or low == "workspace.blood":
            continue
        data = p.read_bytes()
        dst = files_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        tree.append({
            "path": rel,
            "mode": "100644",
            "type": "blob",
            "sha": git_blob_sha1(data),
            "size": len(data),
        })

    tree_obj = {"sha": commit, "truncated": False, "tree": tree}
    (rel_root / "tree.json").write_text(json.dumps(tree_obj, separators=(",", ":")) + "\n", encoding="utf-8")
    b = base_url.rstrip("/")
    return {
        "tree_url": f"{b}/releases/{ver}/tree.json",
        "raw_base": f"{b}/releases/{ver}/files/",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build uwucammie.com VPS release manifest and delta tree")
    ap.add_argument("--version", required=True, help="Release version (e.g. 1.2.7)")
    ap.add_argument("--commit", required=True, help="Git commit SHA")
    ap.add_argument("--notes", default="", help="Short release summary")
    ap.add_argument("--assets-dir", type=pathlib.Path, required=True, help="Directory holding release installers/zips")
    ap.add_argument("--export-dir", type=pathlib.Path, help="Exported publishable source tree for delta updates")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output staging directory")
    ap.add_argument("--base-url", default="https://www.uwucammie.com/infamous/downloads")
    ap.add_argument("--page-url", default="https://www.uwucammie.com/infamous/")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ver = args.version.lstrip("v")
    manifest: dict = {
        "version": ver,
        "commit": args.commit,
        "released_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": args.notes,
        "page_url": args.page_url,
    }

    asset_map = {
        "windows_setup": "inFamous.Setup.exe",
        "windows_portable": f"inFAMOUSreborn-{ver}-win64.zip",
        "linux_setup": "inFamous-Setup-linux-x64",
        "linux_portable": f"inFAMOUSreborn-{ver}-linux-x64.tar.gz",
    }
    for key, fname in asset_map.items():
        info = stage_asset(args.assets_dir, args.out_dir, fname, args.base_url)
        if info is not None:
            manifest[key] = info

    if args.export_dir is not None:
        manifest["source_tree"] = build_source_tree(args.export_dir, args.out_dir, ver, args.commit, args.base_url)

    out_manifest = args.out_dir / "manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_manifest} (version={ver}, assets={[k for k in asset_map if k in manifest]}, tree={'source_tree' in manifest})")


if __name__ == "__main__":
    main()
