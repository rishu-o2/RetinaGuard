"""Package RetinaGuard codebase and 512x512 preprocessed cache for Colab GPU training.

Outputs:
  - code.zip: ml/, configs/, requirements manifests. Strictly no data, runs, weights, .env, or secrets.
  - cache_512.zip: data/processed/cache_512/aptos (3,662 images) and data/processed/splits_v2.csv.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Strict blacklist of file patterns that MUST NEVER enter code.zip
SECRET_AND_BINARY_PATTERNS = [
    "*.env*",
    "*.key",
    "*.pem",
    "*.crt",
    "*.secret*",
    "*.token*",
    "*.credential*",
    "*.pt",
    "*.pth",
    "*.onnx",
    "*.bin",
    "*.ckpt",
    "*.npz",
    "*.db*",
    "*.sqlite*",
]

EXCLUDED_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "runs",
    "evaluation",
    "exports",
    "node_modules",
    ".git",
    ".github",
    ".vscode",
    ".idea",
    "dist",
    "build",
}


def is_blocked(path: Path) -> bool:
    name = path.name.lower()
    for pattern in SECRET_AND_BINARY_PATTERNS:
        if fnmatch.fnmatch(name, pattern):
            return True
    return False


def build_code_zip(out_path: Path) -> tuple[int, list[str]]:
    """Package code files into zip."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    included_files: list[tuple[Path, str]] = []

    # 1. ml/ directory
    ml_root = REPO_ROOT / "ml"
    for root, dirs, files in os.walk(ml_root):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIR_NAMES]
        for f in files:
            fp = Path(root) / f
            if is_blocked(fp):
                continue
            arcname = fp.relative_to(REPO_ROOT).as_posix()
            included_files.append((fp, arcname))

    # 2. configs/ directory
    configs_root = REPO_ROOT / "configs"
    for root, dirs, files in os.walk(configs_root):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIR_NAMES]
        for f in files:
            fp = Path(root) / f
            if is_blocked(fp):
                continue
            arcname = fp.relative_to(REPO_ROOT).as_posix()
            included_files.append((fp, arcname))

    # 3. Root requirement / build manifests
    for req_file in ["pyproject.toml", "requirements.txt", "Makefile"]:
        fp = REPO_ROOT / req_file
        if fp.exists() and not is_blocked(fp):
            included_files.append((fp, req_file))

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp, arcname in included_files:
            zf.write(fp, arcname=arcname)

    return out_path.stat().st_size, [arc for _, arc in included_files]


def build_cache_zip(out_path: Path) -> tuple[int, int]:
    """Package cache_512/aptos and splits_v2.csv."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = REPO_ROOT / "data" / "processed" / "cache_512" / "aptos"
    splits_file = REPO_ROOT / "data" / "processed" / "splits_v2.csv"

    if not cache_dir.exists():
        raise FileNotFoundError(f"Cache directory not found: {cache_dir}")
    if not splits_file.exists():
        raise FileNotFoundError(f"Splits manifest not found: {splits_file}")

    image_count = 0
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. splits_v2.csv
        zf.write(splits_file, arcname="data/processed/splits_v2.csv")

        # 2. Cached images
        for entry in os.scandir(cache_dir):
            if entry.is_file() and entry.name.lower().endswith((".png", ".jpg")):
                arcname = f"data/processed/cache_512/aptos/{entry.name}"
                zf.write(entry.path, arcname=arcname)
                image_count += 1

    return out_path.stat().st_size, image_count


def verify_zip_security(zip_path: Path) -> list[str]:
    """Audit zip contents for secret or binary patterns."""
    violations = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            base = os.path.basename(name).lower()
            for pattern in SECRET_AND_BINARY_PATTERNS:
                if fnmatch.fnmatch(base, pattern):
                    violations.append(f"Blocked pattern match ({pattern}): {name}")
            if name.startswith("data/") or name.startswith("runs/") or "/runs/" in name:
                violations.append(f"Data or run directory leak: {name}")
    return violations


def get_top_level_paths(zip_path: Path) -> list[str]:
    """Return unique top-level directories/files in zip."""
    top_levels = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            parts = name.split("/")
            if parts:
                top_levels.add(parts[0])
    return sorted(top_levels)


def main():
    parser = argparse.ArgumentParser(description="Package code and cache for Google Colab GPU training.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "dist_colab",
        help="Directory to save code.zip and cache_512.zip (default: dist_colab)",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    code_zip_path = out_dir / "code.zip"
    cache_zip_path = out_dir / "cache_512.zip"

    print("=" * 65)
    print("  Packaging RetinaGuard for Colab GPU Training")
    print("=" * 65)

    # 1. Build code.zip
    print(f"\n[1/2] Building {code_zip_path.name}...")
    code_size, code_entries = build_code_zip(code_zip_path)
    code_mb = code_size / (1024 * 1024)
    print(f"      Size: {code_mb:.2f} MB ({code_size:,} bytes, {len(code_entries)} files)")

    # Audit code.zip
    violations = verify_zip_security(code_zip_path)
    if violations:
        code_zip_path.unlink(missing_ok=True)
        raise RuntimeError(f"SECURITY AUDIT FAILED for {code_zip_path.name}:\n" + "\n".join(violations))
    print("      Security Audit: PASSED (Zero .env, keys, weights, data, or credentials)")
    top_code = get_top_level_paths(code_zip_path)
    print(f"      Top-level entries: {top_code}")

    # 2. Build cache_512.zip
    print(f"\n[2/2] Building {cache_zip_path.name}...")
    cache_size, img_count = build_cache_zip(cache_zip_path)
    cache_mb = cache_size / (1024 * 1024)
    print(f"      Size: {cache_mb:.2f} MB ({cache_size:,} bytes, {img_count} images)")
    top_cache = get_top_level_paths(cache_zip_path)
    print(f"      Top-level entries: {top_cache}")
    assert img_count == 3662, f"Expected 3662 images in cache, got {img_count}"

    print("\n" + "=" * 65)
    print("  Packaging Summary")
    print("=" * 65)
    print(f"  code.zip      : {code_zip_path.resolve()} ({code_mb:.2f} MB)")
    print(f"  cache_512.zip : {cache_zip_path.resolve()} ({cache_mb:.2f} MB, {img_count} images)")
    print("  Colab instructions: Upload both zip files to Google Drive under MyDrive/RetinaGuard/")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
