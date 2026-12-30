"""Recompute the original SR5 certificate and the two exact 16-real fibres."""

from __future__ import annotations

import pytest
import sympy as sp

from study.exp77_sr5_geometric_group import _verify_fk, check


def test_geometric_group_and_physical_witnesses():
    result = check()
    assert result["exp76_coefficients_matched"] == 17
    first, second = result["poses"]
    assert first["real_in_limits"] == second["real_in_limits"] == 16
    assert first["cycles"] == {89: [16], 23: [1, 15], 151: [1, 2, 13]}
    assert second["cycles"] == {89: [7, 9]}
    assert (first["disc_mod_89"], second["disc_mod_89"]) == (56, 34)


def test_wrong_pose_rejected_in_quotient():
    t = sp.Symbol("t")
    f = sp.Poly(t**2 - 2, t, domain=sp.QQ)
    wrong = sp.eye(4)
    wrong[1, 3] = 1
    with pytest.raises(AssertionError):
        _verify_fk([sp.eye(4)] * 6, wrong, [sp.Poly(0, t, domain=sp.QQ)] * 6, f)
