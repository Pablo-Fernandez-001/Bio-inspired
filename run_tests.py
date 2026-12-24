"""Run isolated example suites, including the reviewed clonal course transcription."""

from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    folders = sorted(folder for folder in root.iterdir()
                     if folder.is_dir() and any(folder.glob("test*.py")))
    failures = []
    for folder in folders:
        print(f"\n=== {folder.name} ===", flush=True)
        result = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover",
                                 "-s", str(folder), "-v"], cwd=root, check=False)
        if result.returncode:
            failures.append(folder.name)
    print(f"\nSuites: {len(folders)}; failed: {len(failures)}", flush=True)
    if failures:
        print("Failed suites:", ", ".join(failures))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
