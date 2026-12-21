#!/usr/bin/env python
"""Optional AND gate around this installation's convergence_test_samples.py."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    from RIFT.misc.fit_check import gate

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--fit-report", required=True)
    parser.add_argument("--min-raw-fraction", type=float, required=True)
    parser.add_argument("--max-shift-mb", type=float, required=True)
    parser.add_argument("--samples", action="append", required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--write-file-on-success", required=True, type=Path)
    args, rest = parser.parse_known_args()
    marker = args.write_file_on_success
    if len(args.samples) != 2 or marker.exists():
        parser.error("need current and previous samples and a fresh marker path")
    # A Python crash also exits 1. Require the child's private success marker.
    with TemporaryDirectory() as directory:
        proof = Path(directory) / "passed"
        cmd = [sys.executable, str(Path(__file__).with_name("convergence_test_samples.py")),
               "--samples", args.samples[0], "--samples", args.samples[1],
               "--iteration", str(args.iteration), "--write-file-on-success", str(proof)]
        result = subprocess.run(cmd + rest, check=False)
        if result.returncode == 0 and not proof.exists():
            return 0
        if result.returncode != 1 or not proof.is_file():
            return 2
    if not gate(args.fit_report, args.samples[0], args.iteration,
                args.min_raw_fraction, args.max_shift_mb):
        print("Fit check vetoed convergence")
        return 0
    marker.touch(exist_ok=False)
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Fit gate error: {exc}", file=sys.stderr)
        sys.exit(2)
