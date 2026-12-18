# -*- coding: utf-8 -*-
"""End-to-end reproduction runner for all ISOLET experiments and verification.
一键按序复现全部 ISOLET 实验、生成论文配图并执行一致性核查。

Usage / 用法:
    python experiments/run_all.py              # Full reproduction + verification
    python experiments/run_all.py --verify-only  # Run verify_all.py only
"""

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = [
    "experiment_matrix.py",
    "experiment_figures.py",
    "experiment_error.py",
    "experiment_gamma.py",
    "experiment_tuning.py",
    "experiment_fusion.py",
    "experiment_significance.py",
    "experiment_collapse.py",
    "experiment_speaker.py",
    "verify_all.py",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce all ISOLET experiments.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run only verify_all.py against existing JSON outputs.",
    )
    args = parser.parse_args()

    queue = ["verify_all.py"] if args.verify_only else SCRIPTS
    t_start = time.time()

    for idx, script in enumerate(queue, 1):
        path = os.path.join(HERE, script)
        print(f"\n=== [{idx}/{len(queue)}] Running {script} ===", flush=True)
        t0 = time.time()
        res = subprocess.run([sys.executable, path], cwd=HERE)
        if res.returncode != 0:
            print(f"[ERROR] {script} exited with code {res.returncode}", flush=True)
            return res.returncode
        print(f"[OK] {script} finished in {time.time() - t0:.1f}s", flush=True)

    print(f"\n[DONE] All {len(queue)} step(s) succeeded in {time.time() - t_start:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
