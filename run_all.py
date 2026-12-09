#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")

# pipeline execution order
STEPS = [
    ["02_landscape.py"],
    ["03_attractor_model.py", "fit", "M1"],
    ["03_attractor_model.py", "fit", "M2"],
    ["03_attractor_model.py", "fit", "M2p"],
    ["03_attractor_model.py", "fit", "M3"],
    ["03_attractor_model.py", "fit", "M4"],
    ["03_attractor_model.py", "oos", "M1"],
    ["03_attractor_model.py", "oos", "M2"],
    ["03_attractor_model.py", "oos", "M2p"],
    ["03_attractor_model.py", "oos", "M3"],
    ["03_attractor_model.py", "oos", "M4"],
    ["03_attractor_model.py", "rec", "A"],
    ["03_attractor_model.py", "rec", "B"],
    ["03_attractor_model.py", "rec", "C"],
    ["03_attractor_model.py", "post"],
    ["04_individual.py"],
    ["05_clinical.py"],
    ["05b_taskfree.py"],
    ["11a_ipw_and_leakfree_cv.py"],
    ["11b_circuit_cv_and_m4_ext.py"],
    ["12_rigorous_cortex_audit.py"],
    ["13_supplemental_robustness_checks.py"],
    ["06_figures.py"],
    ["07_numbers.py"],
    ["09_verify.py"],
]

# run all pipeline stages
def main():
    parser = argparse.ArgumentParser(description="Run LatAttr analysis pipeline.")
    parser.add_argument("--supplemental-only", action="store_true",
                        help="Run only the fast supplemental null-model & robustness checks (13_supplemental_robustness_checks.py).")
    args = parser.parse_args()

    steps = [["13_supplemental_robustness_checks.py"]] if args.supplemental_only else STEPS
    for cmd in steps:
        print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
        subprocess.run([sys.executable, os.path.join(SRC, cmd[0]), *cmd[1:]], cwd=SRC, check=True)
    print("\nAll requested steps completed successfully.")

if __name__ == "__main__":
    main()
