"""Colab session setup: copy the dataset zips from the shared Drive to Colab's local disk and unzip them.

Run it at the start of every Colab session, AFTER mounting Drive in the notebook
(drive.mount only works inside the notebook, not in a `!python` subprocess):

    from google.colab import drive; drive.mount('/content/drive')
    !python -m common.colab_setup                      # original + filtered
    !python -m common.colab_setup --parts continuous   # the 305 frames (tracking)

Training reads thousands of small images; reading them from Drive is very slow,
so they are copied once to /content/data (fast local disk, erased at the end of the session).

    MyDrive/BeeTrackingProject/data/bee_original.zip  ──►  /content/data/original/
    MyDrive/BeeTrackingProject/data/bee_filtered.zip  ──►  /content/data/filtered/
    MyDrive/BeeTrackingProject/data/continuous_frames.zip ──► /content/data/continuous/
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import zipfile

from common.paths import DRIVE_ROOT, IN_COLAB, PROCESSED_DIR

ZIPS = {"original": "bee_original.zip", "filtered": "bee_filtered.zip", "continuous": "continuous_frames.zip"}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def count_images(folder) -> int:
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if folder.is_dir() else 0


def check_part(part: str) -> list[str]:
    """Compare the extracted files with the counts in meta.json. Returns the problems found."""
    target = PROCESSED_DIR / part
    meta_file = target / "meta.json"
    if not meta_file.exists():
        return [f"{meta_file} missing"]
    meta = json.loads(meta_file.read_text())
    if part == "continuous":
        expected = {"images": meta["frames"]}
    else:
        expected = {f"images/{s}": c["images"] for s, c in meta["counts"].items()}
        expected |= {f"labels/{s}": c["images"] for s, c in meta["counts"].items()}
    problems = []
    for sub, n in expected.items():
        folder = target / sub
        found = count_images(folder) if sub.startswith("images") else \
            (sum(1 for p in folder.glob("*.txt")) if folder.is_dir() else 0)
        if found != n:
            problems.append(f"{folder}: {found} files, expected {n}")
    return problems


def setup_part(part: str, force: bool) -> None:
    target = PROCESSED_DIR / part
    if target.is_dir() and any(target.iterdir()) and not force:
        problems = check_part(part)
        if not problems:
            print(f"  {part:<10} already in {target} (use --force to copy it again)")
            return
        print(f"  {part:<10} incomplete in {target}, copying it again:")
        for problem in problems:
            print(f"    {problem}")
    source = DRIVE_ROOT / "data" / ZIPS[part]
    if not source.exists():
        sys.exit(f"{source} not found. Check that the BeeTracking folder is shared with you and that "
                 "you added a shortcut to it in 'My Drive' (Shared with me → Organize → Add shortcut).")

    start = time.perf_counter()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    local_zip = PROCESSED_DIR / ZIPS[part]
    shutil.copy(source, local_zip)  # one big sequential read from Drive, then fast local unzip
    if target.exists():
        shutil.rmtree(target)
    with zipfile.ZipFile(local_zip) as archive:
        bad = archive.testzip()
        if bad is not None:
            sys.exit(f"{source} is corrupted (first bad file: {bad}). Upload the zip to Drive again.")
        archive.extractall(PROCESSED_DIR)
    local_zip.unlink()
    problems = check_part(part)
    if problems:
        sys.exit(f"{source} is incomplete:\n    " + "\n    ".join(problems) + "\n"
                 "Rebuild it locally (python -m common.prepare_dataset --only " + part + " --zip) "
                 "and upload it to Drive again, replacing the old one.")
    n_images = sum(1 for p in target.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    print(f"  {part:<10} {n_images} images -> {target}  ({time.perf_counter() - start:.0f}s)")


def print_gpu() -> None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.strip()
        print(f"GPU: {out}")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("GPU: none. In Colab: Runtime → Change runtime type → T4 GPU.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", choices=list(ZIPS), default=["original", "filtered"])
    parser.add_argument("--force", action="store_true", help="copy and unzip again even if present")
    args = parser.parse_args()

    if not IN_COLAB:
        sys.exit("Not running on Colab. Locally, the data is built with `python -m common.prepare_dataset`.")
    if not DRIVE_ROOT.parent.exists():
        sys.exit("Google Drive is not mounted. Run in a notebook cell first:\n"
                 "  from google.colab import drive; drive.mount('/content/drive')")

    print_gpu()
    print(f"Data: {DRIVE_ROOT / 'data'} -> {PROCESSED_DIR}")
    for part in args.parts:
        setup_part(part, args.force)


if __name__ == "__main__":
    main()
