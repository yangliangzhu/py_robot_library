"""Independent 3+3 elimination for the fixed SR5, using only exact rationals.

Run from the repository root with python3 -m study.exp77_sr5_geometric_group.
See study/summary/05-sr5-geometric-group.md for the group argument.
No saved polynomial enters the solver.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import sympy as sp
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "model/configs/rokae_sr5.yaml"
REFERENCE = ROOT / "study/exp76_sr5_arithmetic_certificate.json"
T = sp.Symbol("t")
# Columns for 1, t1, t2, t1*t2, t3, ... in the tridegree (3,3,3) basis.
BINARY = (0, 16, 4, 20, 1, 17, 5, 21)


def target(dz_mm: int = 0) -> sp.Matrix:
    """A rational flange pose, translated in the base z direction."""
    result = sp.eye(4)
    result[:3, :3] = sp.Matrix([[50, -10, 1], [1, 10, 50], [-10, -49, 10]]) / 51
    result[:3, 3] = sp.Matrix([130, 0, 828 + dz_mm]) / 1000 + sp.Rational(207, 2000) * result[:3, 2]
    return result


def _links():
    # Keep the decimal strings. Constructing rationals from binary floats changes the arm.
    config = yaml.load(CONFIG.read_text(), Loader=yaml.BaseLoader)
    assert config["joint_unit"] == "degree"
    assert list(map(int, config["lower"])) == [-360, -160, -170, -360, -360, -360]
    assert list(map(int, config["upper"])) == [360, 150, 140, 360, 360, 360]
    return [sp.Matrix([[sp.Rational(x) for x in row] for row in m]) for m in config["mat"]]


def _quaternion(a, b):
    x, y = a[1:, 0], b[1:, 0]
    return sp.Matrix.vstack(sp.Matrix([a[0] * b[0] - x.dot(y)]), a[0] * y + b[0] * x + x.cross(y))


def _product(a, b):
    r, s = a[:4, 0], b[:4, 0]
    return sp.Matrix.vstack(_quaternion(r, s), _quaternion(r, b[4:, 0]) + _quaternion(a[4:, 0], s))


def _dual(pose):
    """Projective quaternion from a nonzero column of 4 q q^T, then add translation."""
    r = pose[:3, :3]
    assert r.T * r == sp.eye(3) and r.det() == 1
    assert pose[3, :] == sp.Matrix([[0, 0, 0, 1]])
    v = sp.Matrix([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    proj = sp.zeros(4)
    proj[0, 0] = 1 + r.trace()
    proj[1:, 0], proj[0, 1:] = v, v.T
    proj[1:, 1:] = r + r.T + (1 - r.trace()) * sp.eye(3)
    q = next(proj[:, i] for i in range(4) if proj[i, i])
    return sp.Matrix.vstack(q, _quaternion(sp.Matrix([0, *pose[:3, 3]]), q) / 2)


def _mapping(links, goal):
    """Q^-1 P for the first three joints and the reversed last three."""
    unit, axis = sp.eye(8)[:, 0], sp.eye(8)[:, 3]
    conjugate = sp.diag(1, -1, -1, -1, 1, -1, -1, -1)

    def half(start, chain, reverse):
        columns = [start]
        for frame in chain:
            link = _dual(frame)
            terms = (link, _product(link, axis))
            columns = [_product(c, conjugate * v if reverse else v) for v in terms for c in columns]
        return sp.Matrix.hstack(*columns)

    p = half(unit, links[:3], False)
    q = half(_dual(goal), reversed(links[3:]), True)
    assert p.det() and q.det()
    return q.inv() * p


def _integer_row(row):
    denom = math.lcm(*(v.q for v in row))
    return [int(x * denom) for x in row]


def _reduced(rows):
    """Exact elimination with primitive integer rows to limit coefficient growth."""

    def clear(row, pivot, col):
        if not row[col]:
            return row
        a, b = pivot[col], row[col]
        out = [a * x - b * y for x, y in zip(row, pivot)]
        divisor = math.gcd(*out) or 1
        return [v // divisor for v in out]

    pivots = {}
    for row in rows:
        for i, pivot in pivots.items():
            row = clear(row, pivot, i)
        j = next((i for i, v in enumerate(row) if v), None)
        if j is not None:
            for i, pivot in pivots.items():
                pivots[i] = clear(pivot, row, j)
            pivots[j] = row
    return pivots


def _constraints(mapping):
    """Rows for every 2x2 minor of the three tensor unfoldings, times 8 monomials."""
    flat = _integer_row(list(mapping))
    a = [flat[i : i + 8] for i in range(0, 64, 8)]
    for bit in (1, 2, 4):
        for i, j in itertools.combinations([k for k in range(8) if not k & bit], 2):
            coeff = [0] * 64
            for u, v in itertools.product(range(8), repeat=2):
                coeff[BINARY[u] + BINARY[v]] += a[i][u] * a[j + bit][v] - a[i + bit][u] * a[j][v]
            # Base 4 indexing. Each exponent is at most 2 before shifting.
            for shift in BINARY:
                yield [0] * shift + coeff[: 64 - shift]


def _action(mapping):
    """Read multiplication by t1 from a 16-dimensional nullspace."""
    rows = list(_constraints(mapping))
    # Prefer the highest t1 powers as pivots. Free monomials can then be shifted.
    pivots = _reduced([row[::-1] for row in rows])
    free = [63 - i for i in range(64) if i not in pivots]
    assert len(free) == 16 and max(free) < 48
    basis = sp.zeros(64, 16)
    for k, i in enumerate(free):
        basis[i, k] = 1
        for j, row in pivots.items():
            basis[63 - j, k] = sp.Rational(-row[63 - i], row[j])
    assert sp.Matrix(rows) * basis == sp.zeros(len(rows), 16)
    return basis[[i + 16 for i in free], :], basis


def _coordinates(mapping, action, basis, polynomial):
    """Recover all six half tangents in Q[t]/(f), in the physical joint order."""
    rows = [basis[0, :]]
    for _ in range(15):
        rows.append(rows[-1] * action)
    w = sp.Matrix.vstack(*rows)
    pivots = _reduced(_integer_row(row) for row in w.row_join(sp.eye(16)).tolist())
    assert set(pivots) == set(range(16))
    inv = sp.Matrix(16, 16, lambda i, j: sp.Rational(pivots[i][j + 16], pivots[i][i]))
    assert w * inv == sp.eye(16)
    x = basis[list(BINARY), :] * inv
    y = mapping * x

    def poly(row):
        return sp.Poly.from_list(list(row)[::-1], T, domain=sp.QQ)

    assert poly(x[0, :]).as_expr() == 1 and poly(x[1, :]).as_expr() == T
    scale = sp.invert(poly(y[0, :]), polynomial)
    return [poly(x[i, :]) for i in (1, 2, 4)] + [
        (poly(y[i, :]) * scale) % polynomial for i in (4, 2, 1)
    ]


def _verify_fk(links, goal, angles, f):
    """Check original 4x4 matrices at every algebraic root, including non-real ones."""
    one = sp.Poly(1, T, domain=sp.QQ)
    zero = one * 0
    fk = [[one if i == j else zero for j in range(4)] for i in range(3)]
    for link, t in zip(links, angles):
        den = (one + t * t) % f
        inv = sp.invert(den, f)
        c, s = 2 * inv - 1, (2 * t * inv) % f
        assert (c * c + s * s) % f == one
        for row in fk:
            x, y, z, p = [
                sum((row[i] * link[i, j] for i in range(4) if link[i, j]), zero) for j in range(4)
            ]
            row[:] = [(c * x + s * y) % f, (c * y - s * x) % f, z, p]
    assert all(fk[i][j] == one * goal[i, j] for i in range(3) for j in range(4))


def eliminate(goal):
    """Exact 3+3 reduction for the regular fibres studied here."""
    links = _links()
    mapping = _mapping(links, goal)
    action, basis = _action(mapping)
    f = sp.Poly(action.charpoly(T).as_expr(), T, domain=sp.QQ)
    assert f.degree() == 16 and f.is_sqf
    angles = _coordinates(mapping, action, basis, f)
    _verify_fk(links, goal, angles, f)
    return f.clear_denoms(convert=True)[1].primitive()[1], angles


def _bounds(poly, lo, hi):
    """Rational interval Horner evaluation."""
    low = high = 0
    for v in poly.all_coeffs():
        products = low * lo, low * hi, high * lo, high * hi
        low, high = min(products) + v, max(products) + v
    return low, high


def check_limits(f, angles):
    """All 16 real roots and sufficient rational bounds for joints 2 and 3."""
    intervals = f.intervals(eps=sp.Rational(1, 10**70))
    assert len(intervals) == 16
    for (lo, hi), mult in intervals:
        assert mult == 1
        a, b = _bounds(angles[1], lo, hi)
        assert -1 < a <= b < 1
        a, b = _bounds(angles[2], lo, hi)
        assert -3 < a <= b < sp.Rational(3, 2)
    return intervals


def _geometric_eliminant(goal):
    """Specialize the generic exp76 formula, retaining the full chart denominator."""
    from study.exp76_sr5_arithmetic_certificate import generic_elimination

    symbols, f0, f1, *_ = generic_elimination()
    _, r, z, nr, nz, j, c0 = symbols
    nx, ny, z_axis = goal[:3, 2]
    px, py, height = goal[:3, 3] - sp.Rational(207, 2000) * goal[:3, 2]
    den = 1 + T * T
    rc, rs = (1 - T * T) / den, 2 * T / den
    rho = px * rc + py * rs
    offset = sp.Rational(17, 125) ** 2 - px**2 - py**2
    values = {
        r: rho,
        z: height - sp.Rational(41, 125),
        nr: nx * rc + ny * rs,
        nz: z_axis,
        j: px * nx + py * ny,
        c0: offset,
    }
    first, second = (sp.cancel(h.subs(values)) for h in (f0, f1))
    expr = sp.cancel(den**8 * (first**2 - (rho**2 + offset) * second**2))
    poly = sp.Poly(expr, T, domain=sp.QQ).clear_denoms(convert=True)[1].primitive()[1]
    return poly if poly.LC() > 0 else -poly


def _cycles(poly, p):
    """Degrees of irreducible factors at a good prime, with product check."""
    reduced = sp.Poly(poly.as_expr(), T, modulus=p)
    assert reduced.degree() == 16
    # SymPy 1.9 can return factors in ZZ here. Explicitly put them back in F_p.
    leading, factors = sp.factor_list(reduced)
    product = sp.Poly(leading, T, modulus=p)
    degrees = []
    for factor, exponent in factors:
        factor = sp.Poly(factor.as_expr(), T, modulus=p)
        assert exponent == 1 and factor.is_irreducible
        product *= factor
        degrees.append(factor.degree())
    assert product == reduced
    return sorted(degrees)


def check():
    """Recompute all coefficients and the two discriminant square classes."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable exact checks")
    old = json.loads(REFERENCE.read_text())
    goal = sp.eye(4)
    goal[:3, :3] = sp.Matrix([[sp.Rational(x) for x in row] for row in old["target_rotation"]])
    goal[:3, 3] = sp.Matrix([sp.Rational(x) for x in old["target_position"]])
    reference, _ = eliminate(goal)
    assert list(map(str, reference.all_coeffs())) == old["polynomial_coefficients"]
    assert reference.count_roots() == 8

    results = []
    for dz, primes in [(0, (89, 23, 151)), (1, (89,))]:
        goal = target(dz)
        poly, angles = eliminate(goal)
        assert _geometric_eliminant(goal) == poly
        intervals = check_limits(poly, angles)
        cycles = {p: _cycles(poly, p) for p in primes}
        disc = int(poly.discriminant()) % 89
        results.append(
            dict(
                dz_mm=dz,
                real_in_limits=len(intervals),
                cycles=cycles,
                disc_mod_89=disc,
                primitive_high_to_low=list(map(int, poly.all_coeffs())),
            )
        )
    assert results[0]["cycles"] == {89: [16], 23: [1, 15], 151: [1, 2, 13]}
    assert results[1]["cycles"] == {89: [7, 9]}
    assert pow(results[0]["disc_mod_89"] * results[1]["disc_mod_89"], 44, 89) == 88
    return dict(exp76_coefficients_matched=17, poses=results)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
