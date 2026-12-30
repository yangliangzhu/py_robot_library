"""Solve the fixed SR5 by numerical degree-16 elimination and geometric back-substitution.

The elimination is from exp76. Two scaled tangent-half-angle charts keep real candidates
away from the chart pole. Near multiple roots or singular poses, finite precision can lose
or merge solutions. Every returned branch is independently checked by the model's FK.
"""

from __future__ import annotations

from functools import lru_cache
from math import acos, atan2, cos, hypot, pi, sin, sqrt

import numpy as np

from model.configs.loader import load_robot_config
from model.robot_model_base import RobotModelBase

_OFFSET = 0.136
_FLANGE = 0.1035
_HEIGHT = 0.328
_N = 17
_ANGLES = np.longdouble(2) * np.arccos(np.longdouble(0)) * (np.arange(_N) + 0.5) / _N
_NODES = np.cos(_ANGLES)
_DCT = (2 * np.cos(np.outer(np.arange(_N), _ANGLES))) / _N
_DCT[0] /= 2


@lru_cache(maxsize=1)
def _links():
    return np.array(load_robot_config("rokae_sr5")["param"])


def _pose(pose):
    pose = np.asarray(pose, dtype=float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-9, rtol=0)
        or np.linalg.det(pose[:3, :3]) < 0
    ):
        raise ValueError("Expected a finite 4x4 rigid transform")
    return pose


def _eliminant(k, r, z, nr, nz, f):
    """Eliminate sin(theta), cos(theta) using the two lines and unit circle of exp76."""
    b = 0.1 - 2 * k
    a, b = -0.8 * r - b * z, -0.8 * z + b * r
    c = r * r + z * z + k * k - 0.1 * k
    d, e = -k * nz, k * nr
    return (b * f - e * c) ** 2 + (d * c - a * f) ** 2 - (a * e - b * d) ** 2


def _charts(p, n):
    """Cover both admissible azimuth arcs by t=scale*x, -1<=x<=1."""
    x, y, z = p
    radius = hypot(x, y)
    angle = atan2(y, x)
    nz = n[2]
    nr = n[0] * cos(angle) + n[1] * sin(angle)
    nf = n[1] * cos(angle) - n[0] * sin(angle)
    # |tau| <= offset, where tau = -radius * sin(phi - angle).
    scale = _OFFSET / (radius + sqrt(radius * radius - _OFFSET**2)) if radius > _OFFSET else 1.0
    t = scale * _NODES
    den = 1 + t * t
    cs = (1 - t * t) / den
    sn = 2 * t / den
    for sign, origin in ((1, angle), (-1, angle + pi)):
        r = sign * radius * cs
        tau = -sign * radius * sn
        nr_local = sign * (nr * cs + nf * sn)
        nf_local = sign * (nf * cs - nr * sn)
        k = np.sqrt(np.maximum(0, _OFFSET**2 - tau * tau))

        # The product cancels the sign of k. exp76 gives harmonics of order <=8,
        # so multiplying by den**8 yields a degree <=16 polynomial in x.
        args = (r, z, nr_local, nz, tau * nf_local)
        values = _eliminant(k, *args) * _eliminant(-k, *args) * den**8
        coeff = _DCT @ values
        if not np.any(coeff):
            yield origin
            continue
        roots = np.polynomial.chebyshev.chebroots(np.asarray(coeff, dtype=float))
        for root in roots:
            if abs(root.real) <= 1.0001 and abs(root.imag) <= 0.0001:
                yield origin + 2 * atan2(scale * max(-1.0, min(1.0, root.real)), 1.0)
        # k=0 makes the second equation identically zero if n_phi=0. Include
        # these boundary candidates explicitly for the multiple-root case.
        if radius >= _OFFSET - 1e-12:
            for endpoint in (origin - 2 * atan2(scale, 1.0), origin + 2 * atan2(scale, 1.0)):
                if abs(n[1] * cos(endpoint) - n[0] * sin(endpoint)) < 1e-5:
                    yield endpoint


def _projection(phi, p, n):
    c, s = cos(phi), sin(phi)
    return (c * p[0] + s * p[1], c * p[1] - s * p[0], c * n[0] + s * n[1], c * n[1] - s * n[0])


def _candidates(phi, p, n):
    """Try both displacement signs, retaining line-circle intersections at rank loss."""
    r, tau, nr, nf = _projection(phi, p, n)
    z, nz = p[2], n[2]
    k0 = sqrt(max(0.0, _OFFSET**2 - tau * tau))
    if k0 < 1e-8 and abs(nf) < 1e-13:
        k0 = 0.0
    for k in (k0, -k0) if k0 else (0.0,):
        q4 = atan2(-k, tau)
        b = 0.1 - 2 * k
        a, b = -0.8 * r - b * z, -0.8 * z + b * r
        c = r * r + z * z + k * k - 0.1 * k
        d, e, f = -k * nz, k * nr, tau * nf
        # Select the stronger line and solve it together with the unit circle.
        if a * a + b * b < d * d + e * e:
            a, b, c, d, e, f = d, e, f, a, b, c
        size = hypot(a, b)
        if size < 1e-14 or abs(c) > size + 1e-4:
            continue
        mid, delta = atan2(a, b), acos(max(-1.0, min(1.0, -c / size)))
        for theta in (mid + delta, mid - delta):
            if abs(d * sin(theta) + e * cos(theta) + f) <= 1e-4:
                yield phi, theta, q4


def _refine(phi, theta, q4, p, n):
    """Polish the three scalar constraints without division by k or the determinant."""
    z, nz = p[2], n[2]
    for _ in range(15):
        r, tau, nr, nf = _projection(phi, p, n)
        st, ct = sin(theta), cos(theta)
        k = -_OFFSET * sin(q4)
        lateral = _OFFSET * cos(q4)
        b = 0.1 - 2 * k
        a, b = -0.8 * r - b * z, -0.8 * z + b * r
        proj = nr * ct - nz * st
        f = a * st + b * ct + r * r + z * z + k * k - 0.1 * k
        g = k * proj + lateral * nf
        h = tau - lateral
        if max(abs(f), abs(g), abs(h)) < 1e-14:
            return phi, theta, q4
        jac = [
            [
                tau * (-0.8 * st + (0.1 - 2 * k) * ct + 2 * r),
                a * ct - b * st,
                -lateral * (2 * z * st - 2 * r * ct + 2 * k - 0.1),
            ],
            [k * nf * ct - lateral * nr, -k * (nr * st + nz * ct), -lateral * proj + k * nf],
            [-r, 0.0, -k],
        ]
        try:
            step = np.linalg.solve(jac, [f, g, h])
        except np.linalg.LinAlgError:
            return None
        phi -= step[0]
        theta -= step[1]
        q4 -= step[2]
    return None


def _vertical(p):
    """Solve vertical-flange targets directly. Then w.n=0 reduces to k*sin(theta)=0."""
    x, y, z = p
    radius, angle = hypot(x, y), atan2(y, x)

    # k=0: tau=+/-offset fixes phi, then the remaining line meets the unit circle.
    if radius >= _OFFSET - 1e-14:
        r0 = sqrt(max(0.0, radius * radius - _OFFSET**2))
        if abs(radius - _OFFSET) < 1e-14:
            r0 = 0.0
        for r in (r0, -r0):
            a, b, c = -0.8 * r - 0.1 * z, -0.8 * z + 0.1 * r, r * r + z * z
            size = hypot(a, b)
            if c > size + 1e-14:
                continue
            if size < 1e-14:
                # The line vanishes. Use theta=0 as a representative.
                angles = (0.0,)
            else:
                mid, span = atan2(a, b), acos(max(-1.0, -c / size))
                angles = (mid + span, mid - span)
            for theta in angles:
                yield angle - atan2(_OFFSET, r), theta, 0.0
                yield angle - atan2(-_OFFSET, r), theta, pi

    # sin(theta)=0: the upper arm end has known height, hence at most two radii.
    for theta, ct in ((0.0, 1.0), (pi, -1.0)):
        zu = z - 0.4 * ct
        value = 0.1625 - zu * zu
        if value < -1e-14:
            continue
        ru = sqrt(max(0.0, value))
        for signed in (ru, -ru):
            s = signed - 0.05 * ct
            if abs(s) < 1e-14:
                # If radius=offset this is a family; k=0 already samples it.
                continue
            k = (radius * radius - _OFFSET**2 - s * s) / (2 * s * ct)
            if abs(k) > _OFFSET + 1e-12:
                continue
            r = s + k * ct
            tau0 = sqrt(max(0.0, _OFFSET**2 - k * k))
            for tau in (tau0, -tau0):
                phi = angle - atan2(tau, r) if radius > 1e-14 else 0.0
                yield phi, theta, atan2(-k, tau)


def _branches(p, n):
    if hypot(n[0], n[1]) < 1e-14:
        yield from _vertical(p)
        return
    for guess in _charts(p, n):
        for seed in _candidates(float(guess), p, n):
            result = _refine(*seed, p, n)
            if result is not None:
                yield result


def _backsolve(phi, theta, q4, p, R):
    """Recover the remaining angles by signed projections in the wrist frame."""
    r, _, _, _ = _projection(phi, p, R[:, 2])
    s, c = sin(theta), cos(theta)
    s4, c4 = sin(q4), cos(q4)
    k = -_OFFSET * s4
    ru = r - k * c - 0.4 * s + 0.05 * c
    zu = p[2] + k * s - 0.05 * s - 0.4 * c
    u = atan2(0.4 * ru - 0.05 * zu, 0.05 * ru + 0.4 * zu)
    er = np.array([cos(phi), sin(phi), 0.0])
    ef = np.array([-sin(phi), cos(phi), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    m = s * er + c * ez
    ell = c * er - s * ez
    t4 = c4 * ell + s4 * ef
    w = -s4 * ell + c4 * ef
    s5, c5 = -(t4 @ R[:, 2]), m @ R[:, 2]
    q5 = atan2(s5, c5)
    q6 = atan2(w @ R[:, 0], (c5 * t4 + s5 * m) @ R[:, 0])
    return np.array([phi, u, u - theta, q4, q5, q6])


def _wrap(q):
    return (q + pi) % (2 * pi) - pi


def solve(
    model: RobotModelBase, target: np.ndarray, *, match: float = 1e-7, limits: bool = True
) -> list[np.ndarray]:
    """Recover and verify isolated SR5 branches from a full tool pose.

    Args:
        model: SR5 or SR5 v2, including any fixed base and tool transforms.
        target: Desired world-frame homogeneous transform, shape (4,4), metres.
        match: Merge representatives this close on the six-angle torus, in radians.
        limits: If true, retain one in-bounds representative of each admissible class.

    Returns:
        A list of six-angle arrays in radians. A failed search is not proof of
        infeasibility. No claim is made to enumerate continuous solution families.

    Raises:
        ValueError: If the model or input does not match the indicated contract.
    """
    if len(model.Ms) != 8 or not np.array_equal(model.Ms[1:7], _links()):
        raise ValueError("Expected the six fixed links of rokae_sr5")
    if not np.isfinite(match) or match <= 0:
        raise ValueError("match must be positive and finite")
    target = _pose(target)
    base, tool = _pose(model.Ms[0]), _pose(model.Ms[-1])
    R = base[:3, :3].T @ target[:3, :3] @ tool[:3, :3].T
    p = base[:3, :3].T @ (target[:3, 3] - base[:3, 3]) - R @ tool[:3, 3] - _FLANGE * R[:, 2]
    p[2] -= _HEIGHT
    if np.linalg.norm(p) > 2 * hypot(0.4, 0.05) + _OFFSET + 1e-9:
        return []
    p, n = p.tolist(), R[:, 2].tolist()
    lo, hi = model.lower_bounds, model.upper_bounds
    if limits and (lo.shape != (6,) or hi.shape != (6,) or not np.isfinite([lo, hi]).all()):
        raise ValueError("Expected six finite joint limits")
    out = []
    for result in _branches(p, n):
        q = _wrap(_backsolve(*result, p, R))
        if limits:
            # Keep principal angles when possible; shift by whole turns otherwise.
            low_turn = np.ceil((lo - q - 1e-10) / (2 * pi))
            high_turn = np.floor((hi - q + 1e-10) / (2 * pi))
            q += 2 * pi * np.clip(0.0, low_turn, high_turn)
            if (q < lo - 1e-10).any() or (q > hi + 1e-10).any():
                continue
            q = np.clip(q, lo, hi)
        if any(np.linalg.norm(_wrap(q - old)) < match for old in out):
            continue
        error = np.linalg.norm(np.asarray(model.fk(q)) - target)
        if error < 1e-9:
            out.append(q)
    return out
