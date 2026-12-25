"""Rebuild the simulations and four exact studies in a new, isolated directory."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STEPS = [
    'run_experiments', 'verify_results',
    'sweep_opportunities', 'verify_opportunity_sweep',
    'decompose_incentives', 'verify_incentive_decomposition',
    'run_competition_structure', 'verify_competition_structure',
    'run_attention_discount', 'verify_attention_discount',
    'audit_project',
]


def compare(reference, output):
    """Allow round-off while requiring identical column names, row order and labels."""
    with reference.open(newline='') as left, output.open(newline='') as right:
        for i, (a, b) in enumerate(zip(csv.reader(left), csv.reader(right), strict=True), 1):
            for j, (x, y) in enumerate(zip(a, b, strict=True), 1):
                if x == y:
                    continue
                if not math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(f'{reference.name} row {i}, column {j}: {x} vs {y}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs' / 'baseline',
                        help='New working directory, including a snapshot of the analysis code')
    parser.add_argument('--figures', action='store_true', help='Also rebuild the charts')
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists():
        parser.error('Choose a fresh --output directory to preserve earlier runs.')
    if dest.is_relative_to(ROOT / 'analysis') or dest.is_relative_to(ROOT / 'results'):
        parser.error('Choose an output location outside the source and reference data.')
    dest.mkdir(parents=True)
    shutil.copytree(ROOT / 'analysis', dest / 'analysis',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.*'))
    for name in ('requirements.txt', 'requirements-dev.txt'):
        shutil.copyfile(ROOT / name, dest / name)
    for step in STEPS + (['plot_results'] if args.figures else []):
        print(f'Running {step}', flush=True)
        subprocess.run([sys.executable, '-B', f'analysis/{step}.py'], cwd=dest, check=True)
    for name in ('counterexample_exact.csv', 'fixed_bid_comparisons.csv', 'utility_curve.csv',
                 'attention_discount_2026-12-06/summary.csv'):
        compare(ROOT / 'results' / name, dest / 'results' / name)
    print(f'All checks passed. Reproduction files are in {dest}')


if __name__ == '__main__':
    main()
