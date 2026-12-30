"""Exercise the seed-free, model-specific algebraic solver against the library FK."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from model import ModelFactory
from model.configs.loader import load_robot_config
from model.ik_type import IkType
from study.sr5_algebraic import solve


def _distance(q, other):
    return np.linalg.norm((q - other + np.pi) % (2 * np.pi) - np.pi)


def _check(model, target, out):
    for q in out:
        assert (q >= model.lower_bounds).all()
        assert (q <= model.upper_bounds).all()
        assert np.linalg.norm(np.asarray(model.fk(q)) - target) < 1e-9
    for a, b in combinations(out, 2):
        assert _distance(a, b) >= 1e-7


@pytest.mark.parametrize("name", ["sr5", "sr5_v2"])
def test_sampled_recovery_and_limits(name, backend, rng):
    model = ModelFactory.create(name, backend)
    samples = rng.uniform(model.lower_bounds, model.upper_bounds, size=(24, 6))
    for q in (*samples, model.lower_bounds, model.upper_bounds, np.zeros(6)):
        target = np.asarray(model.fk(q))
        out = solve(model, target)
        _check(model, target, out)
        assert any(_distance(v, q) < 1e-6 for v in out)


@pytest.mark.parametrize("dz", [0.0, 0.001])
def test_all_sixteen_real_roots(backend, dz):
    model = ModelFactory.create("sr5", backend)
    target = np.eye(4)
    target[:3, :3] = np.array([[50, -10, 1], [1, 10, 50], [-10, -49, 10]]) / 51
    target[:3, 3] = [4489 / 34000, 69 / 680, 14421 / 17000 + dz]
    out = solve(model, target)
    _check(model, target, out)
    assert len(out) == 16
    assert min(abs(np.linalg.det(model.jacobian(v))) for v in out) > 1e-4


def test_base_tool_and_half_angle_pole(backend):
    model = ModelFactory.create("sr5", backend)
    base = np.array([[0, 0, -1, 0.3], [0, 1, 0, -0.8], [1, 0, 0, 0.7], [0, 0, 0, 1.0]])
    tool = np.array([[1, 0, 0, 0.05], [0, 0, -1, -0.12], [0, 1, 0, 0.09], [0, 0, 0, 1.0]])
    model.build("mat", IkType.IK_STANDARD, load_robot_config("rokae_sr5"), base=base)
    model.set_tool(tool)
    q = np.array([np.pi, 0.4, -0.9, 0.2, -0.8, 1.3])
    target = np.asarray(model.fk(q))
    out = solve(model, target)
    _check(model, target, out)
    assert any(_distance(v, q) < 1e-7 for v in out)


@pytest.mark.parametrize(
    "q",
    [
        [1.1, 0.4, -0.7, 0.0, 1.1, 0.3],  # k=0
        [1.3, 0.8, 0.8, 1.2, np.pi, -1.0],  # sin(theta)=0
    ],
)
def test_vertical_flange_uses_closed_form(monkeypatch, q):
    def forbidden(*args, **kwargs):
        raise AssertionError("A vertical target needs no polynomial root finder")

    monkeypatch.setattr("study.sr5_algebraic._refine", forbidden)
    monkeypatch.setattr(np.polynomial.chebyshev, "chebroots", forbidden)
    model = ModelFactory.create("sr5", "numpy")
    target = model.fk(q)
    out = solve(model, target)
    _check(model, target, out)
    assert any(_distance(v, q) < 1e-7 for v in out)


def test_joint_turns_and_optional_limit_filter():
    model = ModelFactory.create("sr5", "numpy")
    q = np.array([4.3, 0.7, -0.9, -4.5, 4.2, -4.1])
    target = model.fk(q)
    model.set_bounds(q - 0.01, q + 0.01)
    out = solve(model, target)
    _check(model, target, out)
    assert len(out) == 1 and np.allclose(out[0], q, atol=1e-8, rtol=0)
    model.set_bounds(np.zeros(6), np.zeros(6))
    assert solve(model, target) == []
    assert any(_distance(v, q) < 1e-7 for v in solve(model, target, limits=False))


def test_invalid_and_distant_targets():
    model = ModelFactory.create("sr5", "numpy")
    target = np.eye(4)
    target[0, 3] = 10.0
    assert solve(model, target) == []
    for pose in (np.diag([-1.0, 1.0, 1.0, 1.0]), np.full((4, 4), np.nan), np.eye(3)):
        with pytest.raises(ValueError, match="rigid"):
            solve(model, pose)
    with pytest.raises(ValueError, match="rokae_sr5"):
        solve(ModelFactory.create("aubo_c5", "numpy"), target)


@pytest.mark.parametrize(("name", "count"), [("sr5", 12), ("sr5_v2", 8)])
def test_vertical_flange_branch_bound(name, count):
    model = ModelFactory.create(name, "numpy")
    target = np.eye(4)
    target[:3, 3] = [0.4, 0.0, 0.8315]
    out = solve(model, target)
    _check(model, target, out)
    assert len(out) == count
    assert min(abs(np.linalg.det(model.jacobian(v))) for v in out) > 0.0033


def test_study_entry_point(backend):
    from study.complete_ik import solve_all

    model = ModelFactory.create("sr5", backend)
    target = np.eye(4)
    target[:3, 3] = [0.4, 0.0, 0.8315]
    out = solve_all(model, target, mode="algebraic", match=1e-7)
    assert len(out) == 12
    assert all(v.source == "algebraic" and v.error < 1e-6 for v in out)
    _check(model, target, [v.q for v in out])
