"""Reproduce the fixed SR5 algebraic solver checks on FK-generated targets."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

from model import ModelFactory
from study.sr5_algebraic import solve


def _samples(model, count, vertical):
    rng = np.random.default_rng(20261230)
    for case in range(4 if vertical else 1):
        q = rng.uniform(model.lower_bounds, model.upper_bounds, (count, 6))
        if vertical:
            if case < 2:
                # k = 0. Choose q5 so that the flange z axis is vertical.
                q[:, 3] = case * np.pi
                q[:, 4] = (q[:, 1] - q[:, 2]) * (1 - 2 * case)
            else:
                # theta = 0 and either sign of the flange z axis.
                q[:, 2] = q[:, 1] = rng.uniform(-1.5, 1.5, count)
                q[:, 4] = (case - 2) * np.pi
        yield from q


def benchmark(name, count, vertical=False):
    """Report generating-branch recovery, not generic completeness."""
    arm = ModelFactory.create(name, "numpy")
    recovered = total = branches = 0
    elapsed = worst = 0.0
    for q in _samples(arm, count, vertical):
        goal = arm.fk(q)
        if vertical:
            assert np.linalg.norm(goal[:2, 2]) < 1e-14
        start = perf_counter()
        answers = solve(arm, goal)
        elapsed += perf_counter() - start
        found = False
        for other in answers:
            assert (arm.lower_bounds <= other).all() and (other <= arm.upper_bounds).all()
            error = np.linalg.norm(arm.fk(other) - goal)
            assert error < 1e-9
            worst = max(worst, error)
            delta = (other - q + np.pi) % (2 * np.pi) - np.pi
            found |= np.max(np.abs(delta)) < 1e-6
        total += 1
        recovered += int(found)
        branches += len(answers)
    print(
        f"{name} {'vertical' if vertical else 'general'}: {recovered}/{total} recovered, "
        f"{branches} branches, max FK {worst:.3e}, mean {1e3 * elapsed / total:.3f} ms",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=5000, help="sample count per vertical case")
    args = parser.parse_args()
    if args.batch < 1 or not __debug__:
        parser.error("Use a positive batch size and run without -O.")
    benchmark("sr5", 4 * args.batch)
    benchmark("sr5_v2", 2 * args.batch)
    benchmark("sr5", args.batch, vertical=True)
