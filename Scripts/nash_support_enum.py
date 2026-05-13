# Pure-Python Nash equilibrium enumeration for bimatrix games.
#
# Algorithm: support enumeration (see Avis, Rosenberg, Savani & von Stengel,
# "Enumeration of Nash Equilibria for Two-Player Games", Economic Theory 42,
# 9-37, 2010). For each pair of supports (I, J) of equal size k, solve the
# linear indifference system in exact rationals and verify that the resulting
# strategies satisfy non-negativity, sum-to-one, and best-response conditions
# outside the supports.
#
# All payoffs are expected to be Python ints, Fractions, or strings parsable
# by Fraction (e.g. "3", "3/4"). All output probabilities and payoffs are
# returned as fractions.Fraction values for exact display by the JS frontend.
#
# See THIRD_PARTY_NOTICES.md for related solver-software license notices.

from fractions import Fraction
from itertools import combinations


def _to_frac_matrix(M):
    return [[Fraction(v) if not isinstance(v, Fraction) else v for v in row] for row in M]


def _shape(M):
    return len(M), (len(M[0]) if M else 0)


def find_pure_nash(A, B):
    """All pure-strategy Nash equilibria of the bimatrix (A, B)."""
    A = _to_frac_matrix(A)
    B = _to_frac_matrix(B)
    m, n = _shape(A)
    out = []
    col_max = [max(A[i][j] for i in range(m)) for j in range(n)]
    row_max = [max(B[i][j] for j in range(n)) for i in range(m)]
    for i in range(m):
        for j in range(n):
            if A[i][j] == col_max[j] and B[i][j] == row_max[i]:
                out.append({
                    "support": ((i,), (j,)),
                    "x": [Fraction(1) if k == i else Fraction(0) for k in range(m)],
                    "y": [Fraction(1) if k == j else Fraction(0) for k in range(n)],
                    "u1": A[i][j],
                    "u2": B[i][j],
                    "kind": "pure",
                })
    return out


def _solve_indiff(payoff_for_responder, support_responder, support_strategist):
    """Solve for the strategist's mixed strategy that makes the responder
    indifferent across `support_responder`.

    payoff_for_responder[i][j] is the responder's payoff when responder plays
    pure action i and strategist plays pure action j.
    `support_strategist` lists the strategist's columns with non-zero prob;
    the strategist mixes over these columns only.
    Returns a list of Fractions of length len(support_strategist), or None if
    no unique solution.
    """
    k = len(support_strategist)
    # Build a (k x k) linear system:
    #   - (k-1) indifference equations: u_responder(i_0) - u_responder(i_t) = 0
    #   - 1 sum-to-one equation
    rows = []
    rhs = []
    base = support_responder[0]
    for t in range(1, len(support_responder)):
        i = support_responder[t]
        row = [
            payoff_for_responder[base][j] - payoff_for_responder[i][j]
            for j in support_strategist
        ]
        rows.append(row)
        rhs.append(Fraction(0))
    rows.append([Fraction(1)] * k)
    rhs.append(Fraction(1))
    if len(rows) != k:
        return None
    return _solve_square_fraction_system(rows, rhs)


def _solve_square_fraction_system(rows, rhs):
    """Solve a square linear system over Fractions.

    Returns None if the matrix is singular or inconsistent. This keeps the
    Nash backend independent of sympy; the browser still loads sympy for the
    other exact solvers.
    """
    n = len(rows)
    aug = [[Fraction(v) for v in row] + [Fraction(rhs[i])] for i, row in enumerate(rows)]
    pivot_cols = []
    r = 0
    for c in range(n):
        pivot = None
        for i in range(r, n):
            if aug[i][c] != 0:
                pivot = i
                break
        if pivot is None:
            continue
        aug[r], aug[pivot] = aug[pivot], aug[r]
        div = aug[r][c]
        aug[r] = [v / div for v in aug[r]]
        for i in range(n):
            if i == r:
                continue
            factor = aug[i][c]
            if factor:
                aug[i] = [aug[i][j] - factor * aug[r][j] for j in range(n + 1)]
        pivot_cols.append(c)
        r += 1
        if r == n:
            break

    for i in range(n):
        if all(aug[i][c] == 0 for c in range(n)) and aug[i][n] != 0:
            return None
    if len(pivot_cols) != n:
        return None

    sol = [Fraction(0)] * n
    for row_idx, col_idx in enumerate(pivot_cols):
        sol[col_idx] = aug[row_idx][n]
    return sol


def find_mixed_nash(A, B):
    """All Nash equilibria via support enumeration (pure + mixed).

    Skips strict subsets that are equivalent to pure NEs already found, so the
    same equilibrium isn't duplicated as both a "pure" and a degenerate-mixed
    record.
    """
    A = _to_frac_matrix(A)
    B = _to_frac_matrix(B)
    m, n = _shape(A)
    seen = set()
    out = []

    def fingerprint(x, y):
        return (
            tuple((v.numerator, v.denominator) for v in x),
            tuple((v.numerator, v.denominator) for v in y),
        )

    for k in range(1, min(m, n) + 1):
        for I in combinations(range(m), k):
            for J in combinations(range(n), k):
                # Solve for y (P2's mix over J) so P1 is indifferent across I.
                y_vals = _solve_indiff(A, list(I), list(J))
                if y_vals is None:
                    continue
                if any(v < 0 for v in y_vals):
                    continue
                # Solve for x (P1's mix over I) so P2 is indifferent across J.
                # Need B^T-style: payoff_for_responder[j][i] = B[i][j].
                BT = [[B[i][j] for i in range(m)] for j in range(n)]
                x_vals = _solve_indiff(BT, list(J), list(I))
                if x_vals is None:
                    continue
                if any(v < 0 for v in x_vals):
                    continue

                x = [Fraction(0)] * m
                y = [Fraction(0)] * n
                for idx, i in enumerate(I):
                    x[i] = x_vals[idx]
                for idx, j in enumerate(J):
                    y[j] = y_vals[idx]

                if sum(x) != 1 or sum(y) != 1:
                    continue

                # Best-response check outside the supports.
                u1_sup = sum(A[I[0]][j] * y[j] for j in range(n))
                u2_sup = sum(B[i][J[0]] * x[i] for i in range(m))
                if any(sum(A[i][j] * y[j] for j in range(n)) > u1_sup for i in range(m) if i not in I):
                    continue
                if any(sum(B[i][j] * x[i] for i in range(m)) > u2_sup for j in range(n) if j not in J):
                    continue
                # Ensure indifference rows actually equal u1_sup / u2_sup (filter
                # numerical pseudo-solutions in degenerate games).
                if any(sum(A[i][j] * y[j] for j in range(n)) != u1_sup for i in I):
                    continue
                if any(sum(B[i][j] * x[i] for i in range(m)) != u2_sup for j in J):
                    continue

                fp = fingerprint(x, y)
                if fp in seen:
                    continue
                seen.add(fp)

                u1 = sum(x[i] * A[i][j] * y[j] for i in range(m) for j in range(n))
                u2 = sum(x[i] * B[i][j] * y[j] for i in range(m) for j in range(n))
                kind = "pure" if k == 1 else "mixed"
                out.append({
                    "support": (tuple(I), tuple(J)),
                    "x": x,
                    "y": y,
                    "u1": u1,
                    "u2": u2,
                    "kind": kind,
                })
    return out


def find_all_nash(A, B, mixed=True):
    """All pure NE; optionally also mixed via support enumeration."""
    if not mixed:
        return find_pure_nash(A, B)
    return find_mixed_nash(A, B)
