#!/usr/bin/env python3
"""Small regression suite for the browser solvers.

Run from the repository root:
    python3 tests/test_solvers.py
"""

from __future__ import annotations

import importlib.util
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "Scripts"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bimatrix = load_module("nash_support_enum", SCRIPTS / "nash_support_enum.py")
solver_2x2x2 = load_module("nash_solver_2x2x2", SCRIPTS / "nash_solver_2x2x2.py")

# app.js injects these files in the browser; the tests do the same directly.
SRC_DIR = SCRIPTS / "2x2x2_Games_Equilibria-main"
solver_2x2x2._2x2x2_SRC = {
    name: (SRC_DIR / f"{name}.py").read_text(encoding="utf-8")
    for name in ("hyperbola_equal_distance", "modules", "PartialAlg")
}


def have_sympy():
    try:
        import sympy  # noqa: F401
    except Exception:
        return False
    return True


def fmat(matrix):
    return [[Fraction(v) for v in row] for row in matrix]


def assert_bimatrix_ne(A, B, expected_count=None):
    A = fmat(A)
    B = fmat(B)
    out = bimatrix.find_all_nash(A, B, mixed=True)
    if expected_count is not None:
        assert len(out) == expected_count, out
    m, n = len(A), len(A[0])
    for ne in out:
        x, y = ne["x"], ne["y"]
        u1_by_action = [sum(A[i][j] * y[j] for j in range(n)) for i in range(m)]
        u2_by_action = [sum(B[i][j] * x[i] for i in range(m)) for j in range(n)]
        u1 = sum(x[i] * u1_by_action[i] for i in range(m))
        u2 = sum(y[j] * u2_by_action[j] for j in range(n))
        assert u1 == max(u1_by_action), (ne, u1_by_action)
        assert u2 == max(u2_by_action), (ne, u2_by_action)
    return out


def str_point(point):
    return tuple(str(Fraction(v)) for v in point)


def assert_has_point(points, wanted):
    wanted = str_point(wanted)
    assert wanted in {str_point(p) for p in points}, (wanted, points)


def flatten_2x2x2_points(result):
    points = []
    for component in result["pure_partial"]:
        points.extend(component)
    points.extend(result["completely_mixed"])
    return points


def normalized_from_flat_payoffs(payoffs):
    """Convert full 3-player 2-action payoffs to the solver's difference form."""
    flat = [[Fraction(v) for v in vec] for vec in payoffs]

    def idx(a0, a1, a2):
        return 4 * a0 + 2 * a1 + a2

    pa = [[Fraction(0) for _ in range(4)] for _ in range(3)]
    for player in range(3):
        var1 = (player + 1) % 3
        var2 = (player - 1) % 3
        for v1 in range(2):
            for v2 in range(2):
                acts0 = [0, 0, 0]
                acts1 = [0, 0, 0]
                acts0[player] = 0
                acts1[player] = 1
                acts0[var1] = acts1[var1] = v1
                acts0[var2] = acts1[var2] = v2
                pa[player][v1 + 2 * v2] = flat[player][idx(*acts1)] - flat[player][idx(*acts0)]
    return pa


def pure_ne_from_flat_payoffs(payoffs):
    flat = [[Fraction(v) for v in vec] for vec in payoffs]

    def idx(profile):
        return 4 * profile[0] + 2 * profile[1] + profile[2]

    out = set()
    for profile in product((0, 1), repeat=3):
        ok = True
        for player in range(3):
            alt = list(profile)
            alt[player] = 1 - alt[player]
            if flat[player][idx(tuple(alt))] > flat[player][idx(profile)]:
                ok = False
                break
        if ok:
            out.add(profile)
    return out


def assert_2x2x2(pa, expected_points=()):
    result = solver_2x2x2.solve_2x2x2(pa)
    points = flatten_2x2x2_points(result)
    for point in expected_points:
        assert_has_point(points, point)
    for point in result["completely_mixed"]:
        assert all(Fraction(0) < Fraction(c) < Fraction(1) for c in point), result
    return result


def run_bimatrix_examples():
    pd = assert_bimatrix_ne([[3, 0], [5, 1]], [[3, 5], [0, 1]], expected_count=1)
    assert pd[0]["kind"] == "pure" and pd[0]["x"] == [0, 1] and pd[0]["y"] == [0, 1]

    mp = assert_bimatrix_ne([[1, -1], [-1, 1]], [[-1, 1], [1, -1]], expected_count=1)
    assert mp[0]["x"] == [Fraction(1, 2), Fraction(1, 2)]
    assert mp[0]["y"] == [Fraction(1, 2), Fraction(1, 2)]

    bos = assert_bimatrix_ne([[2, 0], [0, 1]], [[1, 0], [0, 2]], expected_count=3)
    assert any(ne["x"] == [Fraction(2, 3), Fraction(1, 3)] for ne in bos)

    harsanyi = assert_bimatrix_ne([[3, 0], [1, 2]], [[1, 2], [4, 0]], expected_count=1)
    assert harsanyi[0]["x"] == [Fraction(4, 5), Fraction(1, 5)]
    assert harsanyi[0]["y"] == [Fraction(1, 2), Fraction(1, 2)]


def run_2x2x2_examples():
    coordination = [[-2, 0, 0, 2], [-2, 0, 0, 2], [-2, 0, 0, 2]]
    result = assert_2x2x2(
        coordination,
        expected_points=((0, 0, 0), (1, 1, 1), (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2))),
    )
    assert len(result["completely_mixed"]) == 1

    dominant_action_1 = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
    result = assert_2x2x2(dominant_action_1, expected_points=((1, 1, 1),))
    assert result["completely_mixed"] == []

    if have_sympy():
        cyclic_no_pure = [[-1, 1, -1, 1], [-1, 1, -1, 1], [1, -1, 1, -1]]
        result = assert_2x2x2(cyclic_no_pure, expected_points=((Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),))
        assert result["pure_partial"] == []
    else:
        print("Skipping SymPy-only 2x2x2 fallback regression; install sympy to enable it.")

    # Regression: a boundary mixed point should not be placed under
    # `completely_mixed` just because it came from the upstream mixed bucket.
    boundary_case_full_payoffs = [
        [2, 0, -1, 1, 2, 2, -2, 2],
        [-1, -1, -2, -2, -2, -2, 2, -1],
        [0, -1, -2, -2, -2, -1, -2, -2],
    ]
    pa = normalized_from_flat_payoffs(boundary_case_full_payoffs)
    result = assert_2x2x2(pa)
    assert all(Fraction(0) < Fraction(c) < Fraction(1) for pt in result["completely_mixed"] for c in pt)
    assert pure_ne_from_flat_payoffs(boundary_case_full_payoffs) == {(0, 0, 0), (1, 1, 1)}


def main():
    run_bimatrix_examples()
    run_2x2x2_examples()
    print("All solver regression tests passed.")


if __name__ == "__main__":
    main()
