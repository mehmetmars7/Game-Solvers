#!/usr/bin/env python3
"""
Exact mixed Optimin solver for 2x2 games, with a symbolic certificate.

The solver implements the Optimin definition exactly for two-player 2x2 games
in mixed extension.  It uses fractions only: no floating point
arithmetic, no numerical tolerances, and no sampling/approximation.

Notation
--------
Player 1 (row) plays Top with probability x in [0,1].
Player 2 (column) plays Left with probability y in [0,1].

U1 = [[a,b],[c,d]], U2 = [[A,B],[C,D]], where columns are L,R and rows T,B.

For a profile (x,y), the performance vector is
    pi_1(x,y) = inf_{y' in B_2(x,y)} u_1(x,y')
    pi_2(x,y) = inf_{x' in B_1(x,y)} u_2(x',y)
where B_i contains the status quo and all strictly profitable unilateral
deviations of player i.

A profile is optimin iff its performance vector is Pareto-undominated over the
whole mixed square.

What this file returns
----------------------
solve_2x2_optimin(...) returns an OptiminCertificate.  Its `components` field is
a finite exact union of profile components.  Each component is an axis-aligned
point/segment/rectangle with rational open/closed endpoints and an exact formula
for pi on that component.  Rectangles/strips appear in degenerate games; the
zero game is returned as the full square, not just its boundary.

The `domination_certificate` field records exact symbolic dominance checks:
for every target candidate and every dominated parameter interval, it records a
witness component and the exact removed interval.  Virtual witness components
represent one-sided limits from open cells; their inequalities are strict in any
coordinate whose limit is not attained, so they never certify domination by a
nonexistent equal limit point.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction as F
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import json

# ---------------------------------------------------------------------------
# Exact rational helpers
# ---------------------------------------------------------------------------

def sgn(x: F) -> int:
    return (x > 0) - (x < 0)


def to_fraction(x: Any) -> F:
    """Convert exact rational inputs and reject approximate numbers."""
    if isinstance(x, bool):
        raise TypeError("Boolean values are not valid rational payoffs/probabilities.")
    if isinstance(x, F):
        return x
    if isinstance(x, int):
        return F(x, 1)
    if isinstance(x, str):
        s = x.strip()
        if not s:
            raise ValueError("Empty string is not a rational number.")
        if "." in s or "e" in s.lower():
            raise TypeError("Decimal/scientific notation is not allowed; use '3/5', not 0.6.")
        return F(s)
    raise TypeError(
        f"Exact rational input required. Got {type(x).__name__}; "
        "use int, Fraction, or rational strings like '3/5'."
    )


def matrix_to_fraction_2x2(M: Sequence[Sequence[Any]], name: str) -> List[List[F]]:
    rows = [list(row) for row in M]
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        raise ValueError(f"{name} must be a 2x2 matrix.")
    return [[to_fraction(x) for x in row] for row in rows]


def clamp01(x: F) -> Optional[F]:
    return x if F(0) <= x <= F(1) else None


def midpoint(a: F, b: F) -> F:
    return (a + b) / 2


def uniq_sorted(vals: Iterable[F]) -> List[F]:
    return sorted(set(vals))


def fmt_frac(q: F) -> str:
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def frac_json(q: F) -> str:
    return fmt_frac(q)


# ---------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Interval:
    lo: F
    hi: F
    lo_closed: bool = True
    hi_closed: bool = True

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError(f"Bad interval: {self}")

    def empty(self) -> bool:
        return self.lo == self.hi and not (self.lo_closed and self.hi_closed)

    def is_point(self) -> bool:
        return self.lo == self.hi and self.lo_closed and self.hi_closed

    def nondegenerate(self) -> bool:
        return self.lo < self.hi

    def copy(self) -> "Interval":
        return Interval(self.lo, self.hi, self.lo_closed, self.hi_closed)

    def contains(self, t: F) -> bool:
        if t < self.lo or t > self.hi:
            return False
        if t == self.lo and not self.lo_closed:
            return False
        if t == self.hi and not self.hi_closed:
            return False
        return True

    def sample(self) -> F:
        if self.lo < self.hi:
            return midpoint(self.lo, self.hi)
        if self.is_point():
            return self.lo
        raise ValueError("Cannot sample an empty interval.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lo": frac_json(self.lo),
            "hi": frac_json(self.hi),
            "lo_closed": self.lo_closed,
            "hi_closed": self.hi_closed,
        }


def interval_str(I: Interval) -> str:
    if I.is_point():
        return "{" + fmt_frac(I.lo) + "}"
    return ("[" if I.lo_closed else "(") + fmt_frac(I.lo) + ", " + fmt_frac(I.hi) + ("]" if I.hi_closed else ")")


def intersect_intervals(a: Interval, b: Interval) -> Optional[Interval]:
    lo = max(a.lo, b.lo)
    hi = min(a.hi, b.hi)
    if lo > hi:
        return None
    lo_closed = a.contains(lo) and b.contains(lo)
    hi_closed = a.contains(hi) and b.contains(hi)
    out = Interval(lo, hi, lo_closed, hi_closed)
    return None if out.empty() else out


def normalize_intervals(items: Iterable[Interval]) -> List[Interval]:
    base = [I for I in items if not I.empty()]
    base.sort(key=lambda I: (I.lo, not I.lo_closed, I.hi, I.hi_closed))
    merged: List[Interval] = []
    for I in base:
        if not merged:
            merged.append(I)
            continue
        J = merged[-1]
        touch_or_overlap = J.hi > I.lo or (J.hi == I.lo and (J.hi_closed or I.lo_closed))
        if not touch_or_overlap:
            merged.append(I)
            continue
        if I.hi > J.hi:
            hi, hi_closed = I.hi, I.hi_closed
        elif I.hi < J.hi:
            hi, hi_closed = J.hi, J.hi_closed
        else:
            hi, hi_closed = J.hi, J.hi_closed or I.hi_closed
        merged[-1] = Interval(J.lo, hi, J.lo_closed, hi_closed)
    return merged


def subtract_interval(base: Interval, rem: Interval) -> List[Interval]:
    inter = intersect_intervals(base, rem)
    if inter is None:
        return [base]
    out: List[Interval] = []
    if base.lo < inter.lo or (base.lo == inter.lo and base.lo_closed and not inter.lo_closed):
        out.append(Interval(base.lo, inter.lo, base.lo_closed, not inter.lo_closed))
    if inter.hi < base.hi or (inter.hi == base.hi and base.hi_closed and not inter.hi_closed):
        out.append(Interval(inter.hi, base.hi, not inter.hi_closed, base.hi_closed))
    return [I for I in out if not I.empty()]


def subtract_intervals(base_list: Iterable[Interval], rem_list: Iterable[Interval]) -> List[Interval]:
    base = normalize_intervals(base_list)
    for r in normalize_intervals(rem_list):
        nxt: List[Interval] = []
        for b in base:
            nxt.extend(subtract_interval(b, r))
        base = normalize_intervals(nxt)
        if not base:
            break
    return base


def intervals_touch_or_overlap(a: Interval, b: Interval) -> bool:
    return a.hi > b.lo or b.hi > a.lo or (a.hi == b.lo and (a.hi_closed or b.lo_closed)) or (b.hi == a.lo and (b.hi_closed or a.lo_closed))


# ---------------------------------------------------------------------------
# Bilinear expressions on the strategy square
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Expr2:
    """c + xcoef*x + ycoef*y + xycoef*x*y."""
    c: F
    x: F
    y: F
    xy: F = F(0)

    def eval(self, xv: F, yv: F) -> F:
        return self.c + self.x * xv + self.y * yv + self.xy * xv * yv

    def dx_at_y(self, yv: F) -> F:
        return self.x + self.xy * yv

    def dy_at_x(self, xv: F) -> F:
        return self.y + self.xy * xv

    def restrict_y(self, yv: F) -> Tuple[F, F]:
        """Return alpha,beta for alpha*x + beta at fixed y."""
        return self.x + self.xy * yv, self.c + self.y * yv

    def restrict_x(self, xv: F) -> Tuple[F, F]:
        """Return alpha,beta for alpha*y + beta at fixed x."""
        return self.y + self.xy * xv, self.c + self.x * xv

    def to_dict(self) -> Dict[str, str]:
        return {"c": frac_json(self.c), "x": frac_json(self.x), "y": frac_json(self.y), "xy": frac_json(self.xy)}


def expr_independent_of_x(expr: Expr2, y_interval: Interval) -> bool:
    if y_interval.is_point():
        return expr.dx_at_y(y_interval.lo) == 0
    return expr.x == 0 and expr.xy == 0


def expr_independent_of_y(expr: Expr2, x_interval: Interval) -> bool:
    if x_interval.is_point():
        return expr.dy_at_x(x_interval.lo) == 0
    return expr.y == 0 and expr.xy == 0


def sign_affine_on_interval(alpha: F, beta: F, I: Interval) -> int:
    """Sign of alpha*t+beta on an atom interval where the sign is constant."""
    if I.is_point():
        return sgn(alpha * I.lo + beta)
    val = alpha * midpoint(I.lo, I.hi) + beta
    if val == 0:
        # On a nondegenerate atom this can only happen when the affine function
        # is identically zero; roots are inserted as point atoms.
        if alpha == 0 and beta == 0:
            return 0
        raise RuntimeError("Internal partition error: affine sign changes inside an atom.")
    return sgn(val)


# ---------------------------------------------------------------------------
# The 2x2 game and the exact performance function
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Game2x2:
    U1: List[List[F]]
    U2: List[List[F]]
    a: F; b: F; c: F; d: F
    A: F; B: F; C: F; D: F
    alpha1: F; beta1: F
    alpha2: F; beta2: F
    gamma1: F; delta1c: F
    gamma2: F; delta2c: F

    @staticmethod
    def from_payoffs(U1: Sequence[Sequence[Any]], U2: Sequence[Sequence[Any]]) -> "Game2x2":
        U1F = matrix_to_fraction_2x2(U1, "U1")
        U2F = matrix_to_fraction_2x2(U2, "U2")
        a, b = U1F[0]
        c, d = U1F[1]
        A, B = U2F[0]
        C, D = U2F[1]
        alpha1 = a - b - c + d
        beta1 = c - d                       # u1_y slope: alpha1*x + beta1
        alpha2 = A - B - C + D
        beta2 = C - D                       # u2_y slope: alpha2*x + beta2
        gamma1 = a - b - c + d
        delta1c = b - d                     # u1_x slope: gamma1*y + delta1c
        gamma2 = A - B - C + D
        delta2c = B - D                     # u2_x slope: gamma2*y + delta2c
        return Game2x2(U1F, U2F, a, b, c, d, A, B, C, D,
                       alpha1, beta1, alpha2, beta2,
                       gamma1, delta1c, gamma2, delta2c)

    # Expected utilities.
    def u1(self, x: F, y: F) -> F:
        return self.d + (self.b - self.d) * x + (self.c - self.d) * y + self.alpha1 * x * y

    def u2(self, x: F, y: F) -> F:
        return self.D + (self.B - self.D) * x + (self.C - self.D) * y + self.alpha2 * x * y

    # Linear incentive/slope functions.
    def delta2(self, x: F) -> F:
        return self.alpha2 * x + self.beta2        # Column: Left - Right

    def s1(self, x: F) -> F:
        return self.alpha1 * x + self.beta1        # Row payoff slope in y

    def delta1(self, y: F) -> F:
        return self.gamma1 * y + self.delta1c      # Row: Top - Bottom

    def s2(self, y: F) -> F:
        return self.gamma2 * y + self.delta2c      # Column payoff slope in x

    def _root01(self, alpha: F, beta: F) -> Optional[F]:
        if alpha == 0:
            return None
        return clamp01(-beta / alpha)

    def x_delta2_root(self) -> Optional[F]:
        return self._root01(self.alpha2, self.beta2)

    def x_s1_root(self) -> Optional[F]:
        return self._root01(self.alpha1, self.beta1)

    def y_delta1_root(self) -> Optional[F]:
        return self._root01(self.gamma1, self.delta1c)

    def y_s2_root(self) -> Optional[F]:
        return self._root01(self.gamma2, self.delta2c)

    # Useful expressions.
    def expr_u1_status(self) -> Expr2:
        return Expr2(self.d, self.b - self.d, self.c - self.d, self.alpha1)

    def expr_u1_y0(self) -> Expr2:
        return Expr2(self.d, self.b - self.d, F(0), F(0))

    def expr_u1_y1(self) -> Expr2:
        return Expr2(self.c, self.a - self.c, F(0), F(0))

    def expr_u2_status(self) -> Expr2:
        return Expr2(self.D, self.B - self.D, self.C - self.D, self.alpha2)

    def expr_u2_x0(self) -> Expr2:
        return Expr2(self.D, F(0), self.C - self.D, F(0))

    def expr_u2_x1(self) -> Expr2:
        return Expr2(self.B, F(0), self.A - self.B, F(0))

    def pi_at(self, x_raw: Any, y_raw: Any) -> Tuple[F, F]:
        x = to_fraction(x_raw)
        y = to_fraction(y_raw)
        if not (F(0) <= x <= F(1) and F(0) <= y <= F(1)):
            raise ValueError("Mixed probabilities must lie in [0,1].")
        d2 = sgn(self.delta2(x))
        s1s = sgn(self.s1(x))
        if d2 > 0:
            pi1 = self.u1(x, F(1)) if s1s < 0 else self.u1(x, y)
        elif d2 < 0:
            pi1 = self.u1(x, F(0)) if s1s > 0 else self.u1(x, y)
        else:
            pi1 = self.u1(x, y)

        d1 = sgn(self.delta1(y))
        s2s = sgn(self.s2(y))
        if d1 > 0:
            pi2 = self.u2(F(1), y) if s2s < 0 else self.u2(x, y)
        elif d1 < 0:
            pi2 = self.u2(F(0), y) if s2s > 0 else self.u2(x, y)
        else:
            pi2 = self.u2(x, y)
        return pi1, pi2


# ---------------------------------------------------------------------------
# Atoms and profile/performance components
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Atom2D:
    id: int
    x_interval: Interval
    y_interval: Interval
    sign_delta2: int
    sign_s1: int
    sign_delta1: int
    sign_s2: int
    pi1_expr: Expr2
    pi2_expr: Expr2
    pi1_label: str
    pi2_label: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "x_interval": self.x_interval.to_dict(),
            "y_interval": self.y_interval.to_dict(),
            "signs": {
                "delta2(x)": self.sign_delta2,
                "s1(x)": self.sign_s1,
                "delta1(y)": self.sign_delta1,
                "s2(y)": self.sign_s2,
            },
            "pi1_label": self.pi1_label,
            "pi2_label": self.pi2_label,
            "pi1_expr": self.pi1_expr.to_dict(),
            "pi2_expr": self.pi2_expr.to_dict(),
        }


@dataclass(frozen=True)
class Affine1:
    alpha: F
    beta: F

    def val(self, t: F) -> F:
        return self.alpha * t + self.beta

    def to_dict(self) -> Dict[str, str]:
        return {"alpha": frac_json(self.alpha), "beta": frac_json(self.beta)}


@dataclass
class ProfileComponent:
    id: int
    source_atom_id: int
    x_interval: Interval
    y_interval: Interval
    pi1_expr: Expr2
    pi2_expr: Expr2
    param: str                      # 'x', 'y', or 'const'
    param_interval: Interval
    pi1_affine: Affine1
    pi2_affine: Affine1
    role: str = "target"            # 'target', 'dominator', 'solution'
    attained1: bool = True          # used for virtual dominators
    attained2: bool = True
    virtual_reason: str = ""

    def pi_at_param(self, t: F) -> Tuple[F, F]:
        return self.pi1_affine.val(t), self.pi2_affine.val(t)

    def profile_sample_at_param(self, t: F) -> Tuple[F, F]:
        if self.param == "x":
            x = t
            y = self.y_interval.sample()
        elif self.param == "y":
            x = self.x_interval.sample()
            y = t
        else:
            x = self.x_interval.sample()
            y = self.y_interval.sample()
        return x, y

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source_atom_id": self.source_atom_id,
            "role": self.role,
            "x_interval": self.x_interval.to_dict(),
            "y_interval": self.y_interval.to_dict(),
            "param": self.param,
            "param_interval": self.param_interval.to_dict(),
            "pi1_affine_in_param": self.pi1_affine.to_dict(),
            "pi2_affine_in_param": self.pi2_affine.to_dict(),
            "pi1_expr": self.pi1_expr.to_dict(),
            "pi2_expr": self.pi2_expr.to_dict(),
            "attained1": self.attained1,
            "attained2": self.attained2,
            "virtual_reason": self.virtual_reason,
        }


@dataclass(frozen=True)
class DominationRecord:
    target_component_id: int
    witness_component_id: int
    removed_param_interval: Interval
    witness_attained1: bool
    witness_attained2: bool
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_component_id": self.target_component_id,
            "witness_component_id": self.witness_component_id,
            "removed_param_interval": self.removed_param_interval.to_dict(),
            "witness_attained1": self.witness_attained1,
            "witness_attained2": self.witness_attained2,
            "explanation": self.explanation,
        }


@dataclass
class OptiminCertificate:
    game: Game2x2
    atoms: List[Atom2D]
    target_candidates: List[ProfileComponent]
    dominator_components: List[ProfileComponent]
    survivor_param_intervals: Dict[int, List[Interval]]
    components: List[ProfileComponent]
    domination_certificate: List[DominationRecord]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "U1": [[frac_json(v) for v in row] for row in self.game.U1],
            "U2": [[frac_json(v) for v in row] for row in self.game.U2],
            "atoms": [a.to_dict() for a in self.atoms],
            "target_candidates": [c.to_dict() for c in self.target_candidates],
            "dominator_components": [c.to_dict() for c in self.dominator_components],
            "survivor_param_intervals": {
                str(k): [I.to_dict() for I in v] for k, v in self.survivor_param_intervals.items()
            },
            "optimin_components": [c.to_dict() for c in self.components],
            "domination_certificate": [r.to_dict() for r in self.domination_certificate],
        }

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------
# Partition and formula construction
# ---------------------------------------------------------------------------

def one_dim_atoms(critical: Sequence[F]) -> List[Interval]:
    pts = uniq_sorted([F(0), F(1), *[z for z in critical if F(0) <= z <= F(1)]])
    atoms: List[Interval] = []
    for i, z in enumerate(pts):
        atoms.append(Interval(z, z, True, True))
        if i + 1 < len(pts) and z < pts[i + 1]:
            atoms.append(Interval(z, pts[i + 1], False, False))
    atoms.sort(key=lambda I: (I.lo, 0 if I.is_point() else 1, I.hi))
    return atoms


def build_atoms(game: Game2x2) -> List[Atom2D]:
    xcrit = [r for r in (game.x_delta2_root(), game.x_s1_root()) if r is not None]
    ycrit = [r for r in (game.y_delta1_root(), game.y_s2_root()) if r is not None]
    xatoms = one_dim_atoms(xcrit)
    yatoms = one_dim_atoms(ycrit)
    atoms: List[Atom2D] = []
    idx = 0
    for XI in xatoms:
        sd2 = sign_affine_on_interval(game.alpha2, game.beta2, XI)
        ss1 = sign_affine_on_interval(game.alpha1, game.beta1, XI)
        for YI in yatoms:
            sd1 = sign_affine_on_interval(game.gamma1, game.delta1c, YI)
            ss2 = sign_affine_on_interval(game.gamma2, game.delta2c, YI)

            if sd2 > 0:
                if ss1 < 0:
                    pi1, lab1 = game.expr_u1_y1(), "u1(x,1)"
                else:
                    pi1, lab1 = game.expr_u1_status(), "u1(x,y)"
            elif sd2 < 0:
                if ss1 > 0:
                    pi1, lab1 = game.expr_u1_y0(), "u1(x,0)"
                else:
                    pi1, lab1 = game.expr_u1_status(), "u1(x,y)"
            else:
                pi1, lab1 = game.expr_u1_status(), "u1(x,y) [Column indifferent]"

            if sd1 > 0:
                if ss2 < 0:
                    pi2, lab2 = game.expr_u2_x1(), "u2(1,y)"
                else:
                    pi2, lab2 = game.expr_u2_status(), "u2(x,y)"
            elif sd1 < 0:
                if ss2 > 0:
                    pi2, lab2 = game.expr_u2_x0(), "u2(0,y)"
                else:
                    pi2, lab2 = game.expr_u2_status(), "u2(x,y)"
            else:
                pi2, lab2 = game.expr_u2_status(), "u2(x,y) [Row indifferent]"

            atoms.append(Atom2D(idx, XI, YI, sd2, ss1, sd1, ss2, pi1, pi2, lab1, lab2))
            idx += 1
    return atoms


# ---------------------------------------------------------------------------
# Candidate and dominator reductions
# ---------------------------------------------------------------------------

def derivative_signs(atom: Atom2D) -> Tuple[int, int, int, int]:
    """Return signs of d(pi1)/dx, d(pi2)/dx, d(pi1)/dy, d(pi2)/dy on atom."""
    dpi1_dx = sign_affine_on_interval(atom.pi1_expr.xy, atom.pi1_expr.x, atom.y_interval)
    dpi2_dx = sign_affine_on_interval(atom.pi2_expr.xy, atom.pi2_expr.x, atom.y_interval)
    dpi1_dy = sign_affine_on_interval(atom.pi1_expr.xy, atom.pi1_expr.y, atom.x_interval)
    dpi2_dy = sign_affine_on_interval(atom.pi2_expr.xy, atom.pi2_expr.y, atom.x_interval)
    return dpi1_dx, dpi2_dx, dpi1_dy, dpi2_dy


def coord_mode(s1_: int, s2_: int) -> str:
    """Coordinate role from the two performance derivative signs."""
    if s1_ == 0 and s2_ == 0:
        return "free"
    if s1_ >= 0 and s2_ >= 0:
        return "max_hi"
    if s1_ <= 0 and s2_ <= 0:
        return "max_lo"
    return "tradeoff"


def restrict_interval_for_target(I: Interval, mode: str) -> Optional[Interval]:
    if I.is_point():
        return I
    if mode == "free" or mode == "tradeoff":
        return I
    if mode == "max_hi":
        return Interval(I.hi, I.hi, True, True) if I.hi_closed else None
    if mode == "max_lo":
        return Interval(I.lo, I.lo, True, True) if I.lo_closed else None
    raise ValueError(mode)


def restrict_interval_for_dominator(I: Interval, mode: str) -> Tuple[Interval, bool, str]:
    """Return interval used for the upper envelope, whether the chosen endpoint is attained, and reason."""
    if I.is_point() or mode in ("free", "tradeoff"):
        return I, True, ""
    if mode == "max_hi":
        return Interval(I.hi, I.hi, True, True), I.hi_closed, "upper endpoint of open atom" if not I.hi_closed else ""
    if mode == "max_lo":
        return Interval(I.lo, I.lo, True, True), I.lo_closed, "lower endpoint of open atom" if not I.lo_closed else ""
    raise ValueError(mode)


def component_from_product(
    *,
    cid: int,
    atom: Atom2D,
    XI: Interval,
    YI: Interval,
    role: str,
    attained1: bool = True,
    attained2: bool = True,
    virtual_reason: str = "",
) -> ProfileComponent:
    pi1, pi2 = atom.pi1_expr, atom.pi2_expr
    dep_x = (not expr_independent_of_x(pi1, YI)) or (not expr_independent_of_x(pi2, YI))
    dep_y = (not expr_independent_of_y(pi1, XI)) or (not expr_independent_of_y(pi2, XI))
    x_var = XI.nondegenerate() and dep_x
    y_var = YI.nondegenerate() and dep_y

    if x_var and y_var:
        raise RuntimeError(
            f"Unsupported two-dimensional performance variation on atom {atom.id}. "
            "For 2x2 optimin this should be eliminated by the monotonicity reduction."
        )

    if x_var:
        y0 = YI.sample()
        a1, b1 = pi1.restrict_y(y0)
        a2, b2 = pi2.restrict_y(y0)
        return ProfileComponent(cid, atom.id, XI, YI, pi1, pi2, "x", XI, Affine1(a1, b1), Affine1(a2, b2), role, attained1, attained2, virtual_reason)
    if y_var:
        x0 = XI.sample()
        a1, b1 = pi1.restrict_x(x0)
        a2, b2 = pi2.restrict_x(x0)
        return ProfileComponent(cid, atom.id, XI, YI, pi1, pi2, "y", YI, Affine1(a1, b1), Affine1(a2, b2), role, attained1, attained2, virtual_reason)

    x0 = XI.sample()
    y0 = YI.sample()
    v1 = pi1.eval(x0, y0)
    v2 = pi2.eval(x0, y0)
    P0 = Interval(F(0), F(0), True, True)
    return ProfileComponent(cid, atom.id, XI, YI, pi1, pi2, "const", P0, Affine1(F(0), v1), Affine1(F(0), v2), role, attained1, attained2, virtual_reason)


def target_candidate_from_atom(cid: int, atom: Atom2D) -> Optional[ProfileComponent]:
    sx1, sx2, sy1, sy2 = derivative_signs(atom)
    mx = coord_mode(sx1, sx2)
    my = coord_mode(sy1, sy2)
    XI = restrict_interval_for_target(atom.x_interval, mx)
    if XI is None:
        return None
    YI = restrict_interval_for_target(atom.y_interval, my)
    if YI is None:
        return None
    return component_from_product(cid=cid, atom=atom, XI=XI, YI=YI, role="target")


def dominator_component_from_atom(cid: int, atom: Atom2D) -> ProfileComponent:
    sx1, sx2, sy1, sy2 = derivative_signs(atom)
    mx = coord_mode(sx1, sx2)
    my = coord_mode(sy1, sy2)

    XI, x_attained, x_reason = restrict_interval_for_dominator(atom.x_interval, mx)
    YI, y_attained, y_reason = restrict_interval_for_dominator(atom.y_interval, my)

    attained1 = True
    attained2 = True
    reasons: List[str] = []
    if not x_attained:
        # Moving in the chosen x direction strictly improves any performance coordinate
        # whose x-derivative sign is nonzero on the atom.
        if sx1 != 0:
            attained1 = False
        if sx2 != 0:
            attained2 = False
        reasons.append(f"x uses unattained {x_reason}")
    if not y_attained:
        if sy1 != 0:
            attained1 = False
        if sy2 != 0:
            attained2 = False
        reasons.append(f"y uses unattained {y_reason}")

    comp = component_from_product(
        cid=cid,
        atom=atom,
        XI=XI,
        YI=YI,
        role="dominator",
        attained1=attained1,
        attained2=attained2,
        virtual_reason="; ".join(reasons),
    )
    return comp


# ---------------------------------------------------------------------------
# Exact dominance: affine target component vs affine upper-envelope witness
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Lin:
    alpha: F
    beta: F

    def val(self, t: F) -> F:
        return self.alpha * t + self.beta


def add_eq_point(points: set[F], f: Lin, g: Lin) -> None:
    if f.alpha != g.alpha:
        points.add((g.beta - f.beta) / (f.alpha - g.alpha))


def impose_lower(
    LB: F, lo_closed: bool, bound: F, strict: bool
) -> Tuple[F, bool]:
    closed = not strict
    if bound > LB:
        return bound, closed
    if bound == LB:
        return LB, lo_closed and closed
    return LB, lo_closed


def impose_upper(
    UB: F, hi_closed: bool, bound: F, strict: bool
) -> Tuple[F, bool]:
    closed = not strict
    if bound < UB:
        return bound, closed
    if bound == UB:
        return UB, hi_closed and closed
    return UB, hi_closed


def feasible_s_interval_for_t(target: ProfileComponent, witness: ProfileComponent, t: F) -> Optional[Interval]:
    D = witness.param_interval
    LB, UB = D.lo, D.hi
    lo_closed, hi_closed = D.lo_closed, D.hi_closed

    p1, p2 = target.pi_at_param(t)
    constraints = [
        (witness.pi1_affine.alpha, witness.pi1_affine.beta - p1, not witness.attained1),
        (witness.pi2_affine.alpha, witness.pi2_affine.beta - p2, not witness.attained2),
    ]
    # Each constraint is alpha*s + beta >= 0, or > 0 if strict=True.
    for alpha, beta, strict in constraints:
        if alpha == 0:
            if strict:
                if not (beta > 0):
                    return None
            else:
                if not (beta >= 0):
                    return None
        elif alpha > 0:
            bound = -beta / alpha
            LB, lo_closed = impose_lower(LB, lo_closed, bound, strict)
        else:
            bound = -beta / alpha
            UB, hi_closed = impose_upper(UB, hi_closed, bound, strict)

    if LB > UB:
        return None
    I = Interval(LB, UB, lo_closed, hi_closed)
    if I.empty():
        return None
    return I


def exists_virtual_dominating_at(target: ProfileComponent, witness: ProfileComponent, t: F) -> bool:
    if not target.param_interval.contains(t):
        return False
    S = feasible_s_interval_for_t(target, witness, t)
    if S is None:
        return False

    # If at least one witness coordinate is a strict upper-limit inequality,
    # strict Pareto improvement is guaranteed after choosing the one-sided
    # actual witness close enough to the virtual envelope.
    if (not witness.attained1) or (not witness.attained2):
        return True

    # Otherwise require an actual strict inequality in at least one coordinate.
    candidates: List[F] = []
    if S.lo < S.hi:
        candidates.append(midpoint(S.lo, S.hi))
    if S.lo_closed:
        candidates.append(S.lo)
    if S.hi_closed:
        candidates.append(S.hi)
    p1, p2 = target.pi_at_param(t)
    for s in candidates:
        if not S.contains(s):
            continue
        q1, q2 = witness.pi_at_param(s)
        if q1 >= p1 and q2 >= p2 and (q1 > p1 or q2 > p2):
            return True
    return False


def dominated_param_intervals(target: ProfileComponent, witness: ProfileComponent) -> List[Interval]:
    """Exact parameter intervals of target dominated by witness's upper envelope."""
    Tdom = target.param_interval
    Wdom = witness.param_interval
    points: set[F] = {Tdom.lo, Tdom.hi}

    # s-bound functions in terms of target parameter t.  Constants W.lo/W.hi
    # plus bounds from q_k(s) rel p_k(t).
    funcs: List[Lin] = [Lin(F(0), Wdom.lo), Lin(F(0), Wdom.hi)]
    for q_aff, p_aff in ((witness.pi1_affine, target.pi1_affine), (witness.pi2_affine, target.pi2_affine)):
        # q_alpha*s + q_beta >= p_alpha*t + p_beta
        if q_aff.alpha != 0:
            funcs.append(Lin(p_aff.alpha / q_aff.alpha, (p_aff.beta - q_aff.beta) / q_aff.alpha))
        else:
            # Boundary in t when q_beta == p_alpha*t+p_beta.
            if p_aff.alpha != 0:
                points.add((q_aff.beta - p_aff.beta) / p_aff.alpha)

    for i in range(len(funcs)):
        for j in range(i + 1, len(funcs)):
            add_eq_point(points, funcs[i], funcs[j])

    # Also add target t values where a constraint at witness endpoints becomes tight.
    for s0 in (Wdom.lo, Wdom.hi):
        for q_aff, p_aff in ((witness.pi1_affine, target.pi1_affine), (witness.pi2_affine, target.pi2_affine)):
            # q(s0) = p(t)
            if p_aff.alpha != 0:
                points.add((q_aff.val(s0) - p_aff.beta) / p_aff.alpha)

    pts = sorted(p for p in points if Tdom.lo <= p <= Tdom.hi)
    if not pts:
        pts = [Tdom.lo, Tdom.hi]

    out: List[Interval] = []
    for p in pts:
        if Tdom.contains(p) and exists_virtual_dominating_at(target, witness, p):
            out.append(Interval(p, p, True, True))
    for a, b in zip(pts[:-1], pts[1:]):
        if a == b:
            continue
        m = midpoint(a, b)
        if Tdom.contains(m) and exists_virtual_dominating_at(target, witness, m):
            out.append(Interval(a, b, False, False))
    return normalize_intervals(out)


# ---------------------------------------------------------------------------
# Solution assembly and optional merging
# ---------------------------------------------------------------------------

def solution_component_from_survivor(cid: int, base: ProfileComponent, I: Interval) -> ProfileComponent:
    if base.param == "x":
        XI, YI = I, base.y_interval
    elif base.param == "y":
        XI, YI = base.x_interval, I
    else:
        XI, YI = base.x_interval, base.y_interval
    return ProfileComponent(
        cid,
        base.source_atom_id,
        XI,
        YI,
        base.pi1_expr,
        base.pi2_expr,
        base.param,
        I if base.param != "const" else Interval(F(0), F(0), True, True),
        base.pi1_affine,
        base.pi2_affine,
        role="solution",
    )


def components_equal_except_intervals(a: ProfileComponent, b: ProfileComponent, axis: str) -> bool:
    if a.pi1_expr != b.pi1_expr or a.pi2_expr != b.pi2_expr:
        return False
    if a.param != b.param or a.pi1_affine != b.pi1_affine or a.pi2_affine != b.pi2_affine:
        return False
    if axis == "x":
        return a.y_interval == b.y_interval
    if axis == "y":
        return a.x_interval == b.x_interval
    raise ValueError(axis)


def try_merge_pair(a: ProfileComponent, b: ProfileComponent, new_id: int) -> Optional[ProfileComponent]:
    # Merge along x when y side and exact formulas agree.
    if components_equal_except_intervals(a, b, "x"):
        ints = normalize_intervals([a.x_interval, b.x_interval])
        if len(ints) == 1:
            XI = ints[0]
            param_interval = XI if a.param == "x" else a.param_interval
            return ProfileComponent(new_id, a.source_atom_id, XI, a.y_interval, a.pi1_expr, a.pi2_expr,
                                    a.param, param_interval, a.pi1_affine, a.pi2_affine, "solution")
    # Merge along y when x side and exact formulas agree.
    if components_equal_except_intervals(a, b, "y"):
        ints = normalize_intervals([a.y_interval, b.y_interval])
        if len(ints) == 1:
            YI = ints[0]
            param_interval = YI if a.param == "y" else a.param_interval
            return ProfileComponent(new_id, a.source_atom_id, a.x_interval, YI, a.pi1_expr, a.pi2_expr,
                                    a.param, param_interval, a.pi1_affine, a.pi2_affine, "solution")
    return None


def merge_solution_components(comps: List[ProfileComponent]) -> List[ProfileComponent]:
    # Conservative exact merging.  Components with different restricted formulas
    # are left separate, which is still a complete exact union.
    comps = list(comps)
    changed = True
    while changed:
        changed = False
        n = len(comps)
        used = [False] * n
        new: List[ProfileComponent] = []
        for i in range(n):
            if used[i]:
                continue
            cur = comps[i]
            for j in range(i + 1, n):
                if used[j]:
                    continue
                merged = try_merge_pair(cur, comps[j], len(new))
                if merged is not None:
                    cur = merged
                    used[j] = True
                    changed = True
            used[i] = True
            new.append(cur)
        comps = new
    # Reassign clean ids and sort.
    comps.sort(key=lambda c: (c.x_interval.lo, c.x_interval.hi, c.y_interval.lo, c.y_interval.hi, c.param))
    for k, c in enumerate(comps):
        c.id = k
    return comps


# ---------------------------------------------------------------------------
# Public solver
# ---------------------------------------------------------------------------

def solve_2x2_optimin(U1: Sequence[Sequence[Any]], U2: Sequence[Sequence[Any]]) -> OptiminCertificate:
    game = Game2x2.from_payoffs(U1, U2)
    atoms = build_atoms(game)

    targets: List[ProfileComponent] = []
    for atom in atoms:
        cand = target_candidate_from_atom(len(targets), atom)
        if cand is not None:
            targets.append(cand)

    dominators: List[ProfileComponent] = []
    for atom in atoms:
        dominators.append(dominator_component_from_atom(len(dominators), atom))

    survivors: Dict[int, List[Interval]] = {}
    records: List[DominationRecord] = []
    for target in targets:
        removed_all: List[Interval] = []
        for witness in dominators:
            rem = dominated_param_intervals(target, witness)
            if rem:
                for I in rem:
                    expl = (
                        "For every target parameter in this exact interval, the witness component has "
                        "a parameter satisfying pi_witness >= pi_target, with at least one strict "
                        "inequality. If witness_attainedk is false, the corresponding comparison is "
                        "certified by a strict one-sided upper limit from an open atom."
                    )
                    records.append(DominationRecord(target.id, witness.id, I, witness.attained1, witness.attained2, expl))
                removed_all.extend(rem)
        alive = subtract_intervals([target.param_interval], removed_all)
        if alive:
            survivors[target.id] = alive

    comps: List[ProfileComponent] = []
    for target in targets:
        for I in survivors.get(target.id, []):
            comps.append(solution_component_from_survivor(len(comps), target, I))
    comps = merge_solution_components(comps)

    return OptiminCertificate(game, atoms, targets, dominators, survivors, comps, records)


# ---------------------------------------------------------------------------
# Pretty printing and validation helpers
# ---------------------------------------------------------------------------

def component_kind(c: ProfileComponent) -> str:
    xdim = 0 if c.x_interval.is_point() else 1
    ydim = 0 if c.y_interval.is_point() else 1
    if xdim == 0 and ydim == 0:
        return "point"
    if xdim == 1 and ydim == 0:
        return "horizontal segment"
    if xdim == 0 and ydim == 1:
        return "vertical segment"
    return "rectangle/strip"


def fmt_affine(aff: Affine1, var: str) -> str:
    a, b = aff.alpha, aff.beta
    if a == 0:
        return fmt_frac(b)
    if b == 0:
        return f"{fmt_frac(a)}*{var}"
    sign = "+" if b > 0 else "-"
    return f"{fmt_frac(a)}*{var} {sign} {fmt_frac(abs(b))}"


def pretty_print_solution(cert: OptiminCertificate, *, show_certificate_summary: bool = True) -> None:
    print("Exact mixed-optimin set for the 2x2 game")
    print("U1 =", [[fmt_frac(v) for v in row] for row in cert.game.U1])
    print("U2 =", [[fmt_frac(v) for v in row] for row in cert.game.U2])
    print()
    print(f"Optimin profile components: {len(cert.components)}")
    if not cert.components:
        print("  (none; this should not occur for a finite 2x2 mixed game under this criterion)")
    for k, c in enumerate(cert.components, 1):
        kind = component_kind(c)
        print(f"  #{k}: {kind}")
        print(f"      x in {interval_str(c.x_interval)}, y in {interval_str(c.y_interval)}")
        var = c.param if c.param != "const" else "t"
        if c.param == "const":
            print(f"      pi = ({fmt_frac(c.pi1_affine.beta)}, {fmt_frac(c.pi2_affine.beta)})")
        else:
            print(f"      parameter: {c.param} in {interval_str(c.param_interval)}")
            print(f"      pi({c.param}) = ({fmt_affine(c.pi1_affine, c.param)}, {fmt_affine(c.pi2_affine, c.param)})")
        # Show one exact sample profile from the component.
        try:
            t = c.param_interval.sample()
            x, y = c.profile_sample_at_param(t)
            u1, u2 = cert.game.u1(x, y), cert.game.u2(x, y)
            p1, p2 = cert.game.pi_at(x, y)
            print(f"      sample: x={fmt_frac(x)}, y={fmt_frac(y)}, u=({fmt_frac(u1)}, {fmt_frac(u2)}), pi=({fmt_frac(p1)}, {fmt_frac(p2)})")
        except Exception:
            pass
    if show_certificate_summary:
        print()
        print("Certificate summary")
        print(f"  performance atoms checked: {len(cert.atoms)}")
        print(f"  target candidates before global pruning: {len(cert.target_candidates)}")
        print(f"  upper-envelope witness components: {len(cert.dominator_components)}")
        print(f"  exact domination records: {len(cert.domination_certificate)}")
        print(f"  exact verification: {'passed' if verify_certificate(cert) else 'FAILED'}")


def point_in_component(x: F, y: F, c: ProfileComponent) -> bool:
    return c.x_interval.contains(x) and c.y_interval.contains(y)


def is_reported_optimin(cert: OptiminCertificate, x_raw: Any, y_raw: Any) -> bool:
    x, y = to_fraction(x_raw), to_fraction(y_raw)
    return any(point_in_component(x, y, c) for c in cert.components)


def verify_certificate(cert: OptiminCertificate) -> bool:
    """Exact consistency check for an OptiminCertificate.

    The check recomputes the global pruning from the stored target candidates and
    dominator components, then verifies that no reported solution component is
    dominated by any stored witness component.  This is still symbolic/rational;
    it does not sample floating point grids.
    """
    recomputed: Dict[int, List[Interval]] = {}
    for target in cert.target_candidates:
        removed: List[Interval] = []
        for witness in cert.dominator_components:
            removed.extend(dominated_param_intervals(target, witness))
        alive = subtract_intervals([target.param_interval], removed)
        if alive:
            recomputed[target.id] = alive
    if recomputed != cert.survivor_param_intervals:
        return False

    for comp in cert.components:
        for witness in cert.dominator_components:
            if dominated_param_intervals(comp, witness):
                return False
    return True


def run_self_tests() -> None:
    """Run exact smoke tests covering the derivation example and two regressions."""
    c1 = solve_2x2_optimin([[1, 0], [0, 1]], [[0, 1], [3, 0]])
    assert verify_certificate(c1)
    assert is_reported_optimin(c1, F(0), F(1, 2))
    assert is_reported_optimin(c1, F(1, 2), F(1, 2))
    assert is_reported_optimin(c1, F(3, 4), F(1))
    assert not is_reported_optimin(c1, F(3, 4), F(1, 2))

    # Regression: old boundary-only pruning falsely kept x in (1/2,1), y=0.
    c2 = solve_2x2_optimin([[-3, 0], [0, 0]], [[0, 0], [-1, -2]])
    assert verify_certificate(c2)
    assert not is_reported_optimin(c2, F(3, 4), F(0))
    assert is_reported_optimin(c2, F(1), F(0))

    # Degenerate regression: the whole zero-game square is optimin.
    c3 = solve_2x2_optimin([[0, 0], [0, 0]], [[0, 0], [0, 0]])
    assert verify_certificate(c3)
    assert len(c3.components) == 1
    assert c3.components[0].x_interval == Interval(F(0), F(1), True, True)
    assert c3.components[0].y_interval == Interval(F(0), F(1), True, True)
    for x in (F(0), F(1, 3), F(1)):
        for y in (F(0), F(2, 5), F(1)):
            assert is_reported_optimin(c3, x, y)


def brute_grid_undominated(game: Game2x2, n: int) -> List[Tuple[F, F, F, F]]:
    """Approximate diagnostic only; not used by the exact solver."""
    pts: List[Tuple[F, F, F, F]] = []
    for i in range(n + 1):
        x = F(i, n)
        for j in range(n + 1):
            y = F(j, n)
            p1, p2 = game.pi_at(x, y)
            pts.append((x, y, p1, p2))
    out: List[Tuple[F, F, F, F]] = []
    for P in pts:
        dominated = False
        for Q in pts:
            if Q[2] >= P[2] and Q[3] >= P[3] and (Q[2] > P[2] or Q[3] > P[3]):
                dominated = True
                break
        if not dominated:
            out.append(P)
    return out


# ---------------------------------------------------------------------------
# CLI demo / smoke tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    examples = [
        (
            "derivation.tex example",
            [[1, 0], [0, 1]],
            [[0, 1], [3, 0]],
        ),
        (
            "previous false-positive counterexample",
            [[-3, 0], [0, 0]],
            [[0, 0], [-1, -2]],
        ),
        (
            "zero game, full square",
            [[0, 0], [0, 0]],
            [[0, 0], [0, 0]],
        ),
    ]
    for name, U1, U2 in examples:
        print("\n" + "=" * 72)
        print(name)
        cert = solve_2x2_optimin(U1, U2)
        pretty_print_solution(cert, show_certificate_summary=True)
