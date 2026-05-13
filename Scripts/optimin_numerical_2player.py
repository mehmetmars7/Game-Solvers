#!/usr/bin/env python3
"""
optimin_numerical_2player.py

Find an optimin point in a finite two-player game, allowing mixed strategies.

Core idea
---------
For any candidate mixed profile (p, q), this script computes the exact
optimin performance vector for that candidate, not a sampled approximation of
profitable deviations:

    pi_1(p,q) = inf_{q' in {q} union {u_2(p,q') > u_2(p,q)}} u_1(p,q')
    pi_2(p,q) = inf_{p' in {p} union {u_1(p',q) > u_1(p,q)}} u_2(p',q)

For two-player finite games, each infimum is the value of a one-dimensional
lower-envelope problem over the convex hull of pure-deviation payoff points.
The implementation below computes it with lower convex hulls using floats for
speed.

To get an optimin point, the solver maximizes a positive scalarization of
performance,

    W(p,q) = w_1*pi_1(p,q) + w_2*pi_2(p,q),  w_1,w_2 > 0.

Any global maximizer of W is Pareto-undominated in pi-space, hence is an
optimin point. Numerically, this script uses a hybrid global search:

  * all pure profiles as exact baseline candidates;
  * optional random mixed candidates;
  * scipy.optimize.differential_evolution for robust global search;
  * Powell local polishing of the best candidates;
  * exact Pareto filtering of all candidate profiles using computed pi values.

The mathematical guarantee is conditional on the global optimizer actually
reaching the global maximum. With decimal arithmetic, the returned point is a
numerical certificate, not a symbolic proof. Candidate performance and Pareto
comparisons are computed directly by the exact two-player performance formula.

Usage examples
--------------
Run built-in examples:

    python optimin_numerical_2player.py

Run a JSON game:

    python optimin_numerical_2player.py --game-json game.json --maxiter 800 --popsize 20

where game.json is:

    {"U1": [[...], [...]], "U2": [[...], [...]]}

Write machine-readable output:

    python optimin_numerical_2player.py --game-json game.json --json-out result.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, asdict, field, replace
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import differential_evolution, minimize
    shgo = None  # Browser-optimized build: keep the CLI option but avoid shgo as an import dependency.
except Exception:  # pragma: no cover - useful when scipy is unavailable
    differential_evolution = None
    minimize = None
    shgo = None


Array = np.ndarray


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def _as_float_matrix(name: str, U: Sequence[Sequence[float]]) -> Array:
    arr = np.asarray(U, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D rectangular array")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be nonempty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite entries")
    return arr


def _normalize_simplex(x: Sequence[float], n: int, tol: float = 1e-12) -> Array:
    arr = np.asarray(x, dtype=float).copy()
    if arr.shape != (n,):
        raise ValueError(f"strategy has length {arr.shape[0]}, expected {n}")
    arr[np.abs(arr) <= tol] = 0.0
    if np.any(arr < -tol):
        raise ValueError("strategy contains negative probabilities")
    arr = np.maximum(arr, 0.0)
    s = float(np.sum(arr))
    if s <= tol:
        raise ValueError("strategy probabilities sum to zero")
    arr /= s
    return arr


def _normalize_simplex_batch(X: Sequence[Sequence[float]], n: int, tol: float = 1e-12) -> Array:
    """Normalize a stack of candidate strategies row-by-row."""
    arr = np.asarray(X, dtype=float).copy()
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != n:
        raise ValueError(f"strategy batch must have shape (N, {n})")
    arr[np.abs(arr) <= tol] = 0.0
    if np.any(arr < -tol):
        raise ValueError("strategy batch contains negative probabilities")
    arr = np.maximum(arr, 0.0)
    sums = np.sum(arr, axis=1)
    if np.any(sums <= tol):
        raise ValueError("a strategy in the batch sums to zero")
    arr /= sums[:, None]
    return arr


def _lower_hull_min_y_ge_sorted(x_sorted: Array, y_sorted: Array, threshold: float, eps: float = 1e-12) -> float:
    """
    Lower-envelope query for one already-x-sorted point cloud.

    This is the same geometry as build_lower_hull(...).min_y_ge(...), but it
    avoids allocating/sorting Python tuples inside the hot batch-performance
    loop. Same-x points are compressed by keeping the smallest y.
    """
    xs_raw = np.asarray(x_sorted, dtype=float)
    ys_raw = np.asarray(y_sorted, dtype=float)
    n_raw = int(xs_raw.size)
    if n_raw == 0:
        return math.inf

    xs_list: List[float] = []
    ys_list: List[float] = []
    cur_x = float(xs_raw[0])
    cur_y = float(ys_raw[0])
    for r in range(1, n_raw):
        px = float(xs_raw[r])
        py = float(ys_raw[r])
        if abs(px - cur_x) <= eps:
            if py < cur_y:
                cur_y = py
        else:
            xs_list.append(cur_x)
            ys_list.append(cur_y)
            cur_x, cur_y = px, py
    xs_list.append(cur_x)
    ys_list.append(cur_y)

    hull_x: List[float] = []
    hull_y: List[float] = []
    for px, py in zip(xs_list, ys_list):
        while len(hull_x) >= 2:
            ax, ay = hull_x[-2], hull_y[-2]
            bx, by = hull_x[-1], hull_y[-1]
            cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            if cross <= eps:
                hull_x.pop()
                hull_y.pop()
            else:
                break
        hull_x.append(px)
        hull_y.append(py)

    n = len(hull_x)
    if n == 1:
        return float(hull_y[0])
    xs = np.asarray(hull_x, dtype=float)
    ys = np.asarray(hull_y, dtype=float)
    suffix_min_y = ys.copy()
    for i in range(n - 2, -1, -1):
        suffix_min_y[i] = min(suffix_min_y[i], suffix_min_y[i + 1])

    t = float(threshold)
    i = int(np.searchsorted(xs, t, side="left"))
    if i <= 0:
        y_at_t = float(ys[0])
    elif i >= n:
        y_at_t = float(ys[-1])
    else:
        x1, y1 = float(xs[i - 1]), float(ys[i - 1])
        x2, y2 = float(xs[i]), float(ys[i])
        if abs(x2 - x1) <= 1e-15:
            y_at_t = min(y1, y2)
        else:
            y_at_t = y1 + (y2 - y1) * (t - x1) / (x2 - x1)
    y_right = float(suffix_min_y[i]) if i < n else float(ys[-1])
    return min(y_at_t, y_right)


def one_hot(n: int, i: int) -> Array:
    out = np.zeros(n, dtype=float)
    out[i] = 1.0
    return out


def dominates(a: Tuple[float, float], b: Tuple[float, float], tol: float = 0.0) -> bool:
    """Strict Pareto dominance with optional numerical tolerance."""
    return (
        a[0] >= b[0] - tol
        and a[1] >= b[1] - tol
        and (a[0] > b[0] + tol or a[1] > b[1] + tol)
    )


def fmt_vec(x: Sequence[float], digits: int = 10) -> str:
    return "[" + ", ".join(f"{float(v):.{digits}g}" for v in x) + "]"


def fmt_pair(x: Tuple[float, float], digits: int = 12) -> str:
    return f"({x[0]:.{digits}g}, {x[1]:.{digits}g})"


# ---------------------------------------------------------------------------
# Lower hull performance oracle
# ---------------------------------------------------------------------------


@dataclass
class LowerHull:
    xs: Array
    ys: Array
    suffix_min_y: Array

    def min_y_ge(self, threshold: float) -> float:
        """
        Return min y among the lower convex envelope over x >= threshold.

        This equals min(
            y at the envelope boundary x=threshold,
            smallest envelope vertex y to the right of threshold
        ).
        """
        n = int(self.xs.size)
        if n == 0:
            return math.inf
        if n == 1:
            return float(self.ys[0])

        t = float(threshold)
        i = int(np.searchsorted(self.xs, t, side="left"))

        if i <= 0:
            y_at_t = float(self.ys[0])
        elif i >= n:
            # This should only occur from roundoff when t is just beyond max x.
            y_at_t = float(self.ys[-1])
        else:
            x1, y1 = float(self.xs[i - 1]), float(self.ys[i - 1])
            x2, y2 = float(self.xs[i]), float(self.ys[i])
            if abs(x2 - x1) <= 1e-15:
                y_at_t = min(y1, y2)
            else:
                y_at_t = y1 + (y2 - y1) * (t - x1) / (x2 - x1)

        y_right = float(self.suffix_min_y[i]) if i < n else float(self.ys[-1])
        return min(y_at_t, y_right)


def build_lower_hull(x: Sequence[float], y: Sequence[float], eps: float = 1e-12) -> LowerHull:
    """
    Build the lower convex hull of points (x_i, y_i).

    Same-x points are compressed by keeping the smallest y. This is the
    floating-point analogue of the exact Fraction-based hull used by the 2x2
    solver.
    """
    pts = sorted((float(a), float(b)) for a, b in zip(x, y))
    if not pts:
        return LowerHull(np.array([]), np.array([]), np.array([]))

    compressed: List[Tuple[float, float]] = []
    cur_x, cur_y = pts[0]
    for px, py in pts[1:]:
        if abs(px - cur_x) <= eps:
            cur_y = min(cur_y, py)
        else:
            compressed.append((cur_x, cur_y))
            cur_x, cur_y = px, py
    compressed.append((cur_x, cur_y))

    def cross(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    hull: List[Tuple[float, float]] = []
    for p in compressed:
        while len(hull) >= 2 and cross(hull[-2], hull[-1], p) <= eps:
            hull.pop()
        hull.append(p)

    xs = np.array([p[0] for p in hull], dtype=float)
    ys = np.array([p[1] for p in hull], dtype=float)
    suffix_min_y = ys.copy()
    for i in range(len(ys) - 2, -1, -1):
        suffix_min_y[i] = min(suffix_min_y[i], suffix_min_y[i + 1])
    return LowerHull(xs=xs, ys=ys, suffix_min_y=suffix_min_y)


@dataclass
class Game2P:
    U1: Array
    U2: Array
    m: int
    k: int
    profit_tol: float = 1e-12
    hull_eps: float = 1e-12

    @staticmethod
    def from_matrices(
        U1: Sequence[Sequence[float]],
        U2: Sequence[Sequence[float]],
        profit_tol: float = 1e-12,
        hull_eps: float = 1e-12,
    ) -> "Game2P":
        A = _as_float_matrix("U1", U1)
        B = _as_float_matrix("U2", U2)
        if A.shape != B.shape:
            raise ValueError(f"U1 shape {A.shape} does not match U2 shape {B.shape}")
        return Game2P(U1=A, U2=B, m=A.shape[0], k=A.shape[1], profit_tol=profit_tol, hull_eps=hull_eps)

    def payoff(self, p: Sequence[float], q: Sequence[float]) -> Tuple[float, float]:
        pp = np.asarray(p, dtype=float)
        qq = np.asarray(q, dtype=float)
        return (float(pp @ self.U1 @ qq), float(pp @ self.U2 @ qq))

    def payoff_batch(self, P: Sequence[Sequence[float]], Q: Sequence[Sequence[float]]) -> Tuple[Array, Array]:
        """Expected payoffs for a stack of profiles (P[n], Q[n])."""
        PP = _normalize_simplex_batch(P, self.m)
        QQ = _normalize_simplex_batch(Q, self.k)
        if PP.shape[0] != QQ.shape[0]:
            raise ValueError("P and Q must contain the same number of profiles")
        u1 = np.einsum("ni,ij,nj->n", PP, self.U1, QQ, optimize=True)
        u2 = np.einsum("ni,ij,nj->n", PP, self.U2, QQ, optimize=True)
        return np.asarray(u1, dtype=float), np.asarray(u2, dtype=float)

    def col_points_for_p(self, p: Sequence[float]) -> Tuple[Array, Array]:
        """For pi1: points (x_j, y_j) = (u2(p,e_j), u1(p,e_j))."""
        pp = np.asarray(p, dtype=float)
        x = pp @ self.U2
        y = pp @ self.U1
        return np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    def row_points_for_q(self, q: Sequence[float]) -> Tuple[Array, Array]:
        """For pi2: points (x_i, y_i) = (u1(e_i,q), u2(e_i,q))."""
        qq = np.asarray(q, dtype=float)
        x = self.U1 @ qq
        y = self.U2 @ qq
        return np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    def performance(self, p: Sequence[float], q: Sequence[float]) -> Tuple[float, float]:
        """Compute exact two-player optimin performance pi(p,q) for a candidate."""
        pp = _normalize_simplex(p, self.m)
        qq = _normalize_simplex(q, self.k)
        u1_cur, u2_cur = self.payoff(pp, qq)

        # pi1: player 2 deviates, player 1 evaluates the worst profitable response.
        x_col, y_col = self.col_points_for_p(pp)
        if float(np.max(x_col)) <= u2_cur + self.profit_tol:
            pi1 = u1_cur
        else:
            pi1 = min(u1_cur, build_lower_hull(x_col, y_col, eps=self.hull_eps).min_y_ge(u2_cur))

        # pi2: player 1 deviates, player 2 evaluates the worst profitable response.
        x_row, y_row = self.row_points_for_q(qq)
        if float(np.max(x_row)) <= u1_cur + self.profit_tol:
            pi2 = u2_cur
        else:
            pi2 = min(u2_cur, build_lower_hull(x_row, y_row, eps=self.hull_eps).min_y_ge(u1_cur))

        return (float(pi1), float(pi2))

    def performance_batch(self, P: Sequence[Sequence[float]], Q: Sequence[Sequence[float]]) -> Tuple[Array, Array]:
        """
        Exact two-player optimin performance for many profiles.

        Payoff columns/rows, status-quo tests, and x-sorts are vectorized over
        the batch.  The only per-profile Python work left is the tiny monotone
        lower-hull stack, which is effectively constant-time for the small
        action counts this module targets.
        """
        PP = _normalize_simplex_batch(P, self.m)
        QQ = _normalize_simplex_batch(Q, self.k)
        if PP.shape[0] != QQ.shape[0]:
            raise ValueError("P and Q must contain the same number of profiles")
        N = PP.shape[0]

        u1_cur = np.einsum("ni,ij,nj->n", PP, self.U1, QQ, optimize=True)
        u2_cur = np.einsum("ni,ij,nj->n", PP, self.U2, QQ, optimize=True)

        # pi1: player 2 deviates. x is deviator payoff, y is evaluated payoff.
        x_col = PP @ self.U2
        y_col = PP @ self.U1
        order_col = np.argsort(x_col, axis=1)
        x_col_s = np.take_along_axis(x_col, order_col, axis=1)
        y_col_s = np.take_along_axis(y_col, order_col, axis=1)
        pi1 = np.array(u1_cur, copy=True, dtype=float)
        active1 = np.max(x_col, axis=1) > u2_cur + self.profit_tol
        for n in np.nonzero(active1)[0]:
            val = _lower_hull_min_y_ge_sorted(x_col_s[n], y_col_s[n], float(u2_cur[n]), eps=self.hull_eps)
            pi1[n] = min(float(u1_cur[n]), float(val))

        # pi2: player 1 deviates.
        x_row = QQ @ self.U1.T
        y_row = QQ @ self.U2.T
        order_row = np.argsort(x_row, axis=1)
        x_row_s = np.take_along_axis(x_row, order_row, axis=1)
        y_row_s = np.take_along_axis(y_row, order_row, axis=1)
        pi2 = np.array(u2_cur, copy=True, dtype=float)
        active2 = np.max(x_row, axis=1) > u1_cur + self.profit_tol
        for n in np.nonzero(active2)[0]:
            val = _lower_hull_min_y_ge_sorted(x_row_s[n], y_row_s[n], float(u1_cur[n]), eps=self.hull_eps)
            pi2[n] = min(float(u2_cur[n]), float(val))

        return pi1, pi2


# ---------------------------------------------------------------------------
# Simplex/cube parametrisation for unconstrained global search
# ---------------------------------------------------------------------------


def cube_to_simplex(z: Sequence[float], n: int) -> Array:
    """Surjective stick-breaking map [0,1]^(n-1) -> n-simplex."""
    if n == 1:
        return np.ones(1, dtype=float)
    zz = np.clip(np.asarray(z, dtype=float), 0.0, 1.0)
    if zz.shape[0] != n - 1:
        raise ValueError(f"need {n-1} cube coordinates, got {zz.shape[0]}")
    out = np.zeros(n, dtype=float)
    stick = 1.0
    for i in range(n - 1):
        out[i] = stick * zz[i]
        stick -= out[i]
        if stick <= 1e-15:
            stick = 0.0
    out[-1] = stick
    s = float(np.sum(out))
    if s <= 0:
        out[-1] = 1.0
    else:
        out /= s
    return out


def simplex_to_cube(p: Sequence[float]) -> Array:
    """A right inverse of cube_to_simplex, useful for local starts."""
    pp = _normalize_simplex(p, len(p))
    n = len(pp)
    if n == 1:
        return np.array([], dtype=float)
    z = np.zeros(n - 1, dtype=float)
    stick = 1.0
    for i in range(n - 1):
        if stick <= 1e-15:
            z[i] = 0.0
        else:
            z[i] = np.clip(pp[i] / stick, 0.0, 1.0)
        stick -= pp[i]
    return z


def unpack_profile(x: Sequence[float], m: int, k: int) -> Tuple[Array, Array]:
    xx = np.asarray(x, dtype=float)
    p = cube_to_simplex(xx[: max(0, m - 1)], m)
    q = cube_to_simplex(xx[max(0, m - 1) :], k)
    return p, q


def pack_profile(p: Sequence[float], q: Sequence[float]) -> Array:
    return np.concatenate([simplex_to_cube(p), simplex_to_cube(q)])


# ---------------------------------------------------------------------------
# Candidates and Pareto filtering
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    p: List[float]
    q: List[float]
    u: Tuple[float, float]
    pi: Tuple[float, float]
    scalar: float
    source: str

    def compact_dict(self) -> Dict[str, object]:
        return {
            "p": [float(v) for v in self.p],
            "q": [float(v) for v in self.q],
            "u": [float(self.u[0]), float(self.u[1])],
            "pi": [float(self.pi[0]), float(self.pi[1])],
            "scalar": float(self.scalar),
            "source": self.source,
        }


class CandidateStore:
    def __init__(self, game: Game2P, weight: Tuple[float, float], dedupe_digits: int = 12):
        self.game = game
        self.weight = weight
        self.dedupe_digits = dedupe_digits
        self._seen: set = set()
        self.candidates: List[Candidate] = []

    def _key(self, p: Array, q: Array) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        return (
            tuple(np.round(np.asarray(p, dtype=float), self.dedupe_digits)),
            tuple(np.round(np.asarray(q, dtype=float), self.dedupe_digits)),
        )

    def add(self, p: Sequence[float], q: Sequence[float], source: str) -> Optional[Candidate]:
        pp = _normalize_simplex(p, self.game.m)
        qq = _normalize_simplex(q, self.game.k)
        key = self._key(pp, qq)
        if key in self._seen:
            return None
        self._seen.add(key)
        u = self.game.payoff(pp, qq)
        pi = self.game.performance(pp, qq)
        scalar = float(self.weight[0] * pi[0] + self.weight[1] * pi[1])
        cand = Candidate(p=pp.tolist(), q=qq.tolist(), u=u, pi=pi, scalar=scalar, source=source)
        self.candidates.append(cand)
        return cand

    def add_batch(
        self,
        P: Sequence[Sequence[float]],
        Q: Sequence[Sequence[float]],
        source: str | Sequence[str],
    ) -> List[Candidate]:
        """Add a stack of profiles, evaluating payoffs/performance in one batch."""
        PP = _normalize_simplex_batch(P, self.game.m)
        QQ = _normalize_simplex_batch(Q, self.game.k)
        if PP.shape[0] != QQ.shape[0]:
            raise ValueError("P and Q must contain the same number of profiles")
        N = PP.shape[0]
        sources: List[str]
        if isinstance(source, str):
            sources = [source] * N
        else:
            sources = [str(s) for s in source]
            if len(sources) != N:
                raise ValueError("source list length must match the profile batch")

        keep: List[int] = []
        for n in range(N):
            key = self._key(PP[n], QQ[n])
            if key in self._seen:
                continue
            self._seen.add(key)
            keep.append(n)
        if not keep:
            return []

        idx = np.asarray(keep, dtype=int)
        Pk = PP[idx]
        Qk = QQ[idx]
        u1, u2 = self.game.payoff_batch(Pk, Qk)
        pi1, pi2 = self.game.performance_batch(Pk, Qk)
        scalars = self.weight[0] * pi1 + self.weight[1] * pi2

        out: List[Candidate] = []
        for pos, n in enumerate(keep):
            cand = Candidate(
                p=Pk[pos].tolist(),
                q=Qk[pos].tolist(),
                u=(float(u1[pos]), float(u2[pos])),
                pi=(float(pi1[pos]), float(pi2[pos])),
                scalar=float(scalars[pos]),
                source=sources[n],
            )
            self.candidates.append(cand)
            out.append(cand)
        return out

    def best(self) -> Candidate:
        if not self.candidates:
            raise RuntimeError("no candidates were generated")
        return max(self.candidates, key=lambda c: c.scalar)


def pareto_frontier_2d(candidates: Sequence[Candidate], tol: float = 0.0) -> List[Candidate]:
    """O(n log n) Pareto filtering for two-dimensional performance vectors."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: (-c.pi[0], -c.pi[1], -c.scalar))
    front: List[Candidate] = []
    prior_max_pi2 = -math.inf
    i = 0
    n = len(ordered)
    while i < n:
        group_start_pi1 = float(ordered[i].pi[0])
        group: List[Candidate] = []
        while i < n and float(ordered[i].pi[0]) >= group_start_pi1 - tol:
            group.append(ordered[i])
            i += 1
        group_max_pi2 = max(float(c.pi[1]) for c in group)
        for c in group:
            c_pi2 = float(c.pi[1])
            dominated_by_prior = prior_max_pi2 >= c_pi2 - tol
            dominated_within_group = group_max_pi2 > c_pi2 + tol
            if not dominated_by_prior and not dominated_within_group:
                front.append(c)
        prior_max_pi2 = max(prior_max_pi2, group_max_pi2)
    front.sort(key=lambda c: (-c.pi[0], -c.pi[1], -c.scalar))
    return front


def pareto_frontier(candidates: Sequence[Candidate], tol: float = 0.0) -> List[Candidate]:
    """Compatibility wrapper using the 2D sort-and-sweep implementation."""
    return pareto_frontier_2d(candidates, tol=tol)


# ---------------------------------------------------------------------------
# Search routines
# ---------------------------------------------------------------------------


def random_simplex(n: int, rng: np.random.Generator) -> Array:
    if n == 1:
        return np.ones(1, dtype=float)
    return rng.dirichlet(np.ones(n))


def support_simplex(n: int, support_size: int, rng: np.random.Generator) -> Array:
    support_size = max(1, min(n, int(support_size)))
    idx = rng.choice(n, size=support_size, replace=False)
    probs = rng.dirichlet(np.ones(support_size))
    out = np.zeros(n, dtype=float)
    out[idx] = probs
    return out


def add_baseline_candidates(
    store: CandidateStore,
    rng: np.random.Generator,
    random_candidates: int = 128,
    support_candidates: int = 128,
) -> None:
    game = store.game

    # All pure profiles: cheap, deterministic baseline.
    pure_p = np.repeat(np.eye(game.m, dtype=float), game.k, axis=0)
    pure_q = np.tile(np.eye(game.k, dtype=float), (game.m, 1))
    store.add_batch(pure_p, pure_q, source="pure")

    # The barycenter is a cheap, useful local-polish start for interior optima.
    store.add(
        np.ones(game.m, dtype=float) / game.m,
        np.ones(game.k, dtype=float) / game.k,
        source="uniform",
    )

    # Full-support Dirichlet profiles.
    random_candidates = max(0, int(random_candidates))
    if random_candidates:
        P = rng.dirichlet(np.ones(game.m, dtype=float), size=random_candidates)
        Q = rng.dirichlet(np.ones(game.k, dtype=float), size=random_candidates)
        store.add_batch(P, Q, source="random-full")

    # Sparse-support profiles help find boundary and small-support optima.
    support_candidates = max(0, int(support_candidates))
    if support_candidates:
        max_sp = min(game.m, 4)
        max_sq = min(game.k, 4)
        P = np.zeros((support_candidates, game.m), dtype=float)
        Q = np.zeros((support_candidates, game.k), dtype=float)
        sp_sizes = rng.integers(1, max_sp + 1, size=support_candidates)
        sq_sizes = rng.integers(1, max_sq + 1, size=support_candidates)
        for s in range(1, max_sp + 1):
            rows = np.nonzero(sp_sizes == s)[0]
            if rows.size == 0:
                continue
            probs = rng.dirichlet(np.ones(s, dtype=float), size=rows.size)
            for local, row in enumerate(rows):
                idx = rng.choice(game.m, size=s, replace=False)
                P[row, idx] = probs[local]
        for s in range(1, max_sq + 1):
            rows = np.nonzero(sq_sizes == s)[0]
            if rows.size == 0:
                continue
            probs = rng.dirichlet(np.ones(s, dtype=float), size=rows.size)
            for local, row in enumerate(rows):
                idx = rng.choice(game.k, size=s, replace=False)
                Q[row, idx] = probs[local]
        store.add_batch(P, Q, source="random-support")


def make_objective(game: Game2P, weight: Tuple[float, float]) -> Callable[[Array], float]:
    def objective(x: Array) -> float:
        try:
            p, q = unpack_profile(x, game.m, game.k)
            pi = game.performance(p, q)
            return -float(weight[0] * pi[0] + weight[1] * pi[1])
        except Exception:
            return 1e100

    return objective



def unpack_supported_profile(x: Sequence[float], m: int, k: int, rows: Sequence[int], cols: Sequence[int]) -> Tuple[Array, Array]:
    """Map a cube point to full-length strategies supported on given rows/cols."""
    r = list(rows)
    c = list(cols)
    xx = np.asarray(x, dtype=float)
    p_sub = cube_to_simplex(xx[: max(0, len(r) - 1)], len(r))
    q_sub = cube_to_simplex(xx[max(0, len(r) - 1) :], len(c))
    p = np.zeros(m, dtype=float)
    q = np.zeros(k, dtype=float)
    p[r] = p_sub
    q[c] = q_sub
    return p, q


def make_supported_objective(
    game: Game2P,
    weight: Tuple[float, float],
    rows: Sequence[int],
    cols: Sequence[int],
) -> Callable[[Array], float]:
    def objective(x: Array) -> float:
        try:
            p, q = unpack_supported_profile(x, game.m, game.k, rows, cols)
            pi = game.performance(p, q)
            return -float(weight[0] * pi[0] + weight[1] * pi[1])
        except Exception:
            return 1e100

    return objective


def _positive_sampling_weights(scores: Array) -> Array:
    s = np.asarray(scores, dtype=float)
    s = s - float(np.min(s))
    s = s + 1e-9
    total = float(np.sum(s))
    if total <= 0 or not np.isfinite(total):
        return np.ones_like(s) / len(s)
    return s / total


def choose_support_pairs(
    game: Game2P,
    weight: Tuple[float, float],
    rng: np.random.Generator,
    count: int,
    max_support: int,
) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """
    Generate support pairs for scalable mixed search.

    The supports are deliberately small. Performance is still evaluated against
    the full game: deviations are not restricted to these supports.
    """
    if count <= 0:
        return []
    max_sp = max(1, int(max_support))
    C = weight[0] * game.U1 + weight[1] * game.U2
    row_scores = np.max(C, axis=1)
    col_scores = np.max(C, axis=0)
    row_prob = _positive_sampling_weights(row_scores)
    col_prob = _positive_sampling_weights(col_scores)

    pairs: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    seen: set = set()

    def add(rows: Iterable[int], cols: Iterable[int]) -> None:
        r = tuple(sorted(set(int(i) for i in rows)))
        c = tuple(sorted(set(int(j) for j in cols)))
        if not r or not c:
            return
        key = (r, c)
        if key not in seen:
            seen.add(key)
            pairs.append(key)

    # Deterministic top-score supports.
    top_rows = list(np.argsort(row_scores)[::-1][: min(game.m, max(2 * max_sp, max_sp))])
    top_cols = list(np.argsort(col_scores)[::-1][: min(game.k, max(2 * max_sp, max_sp))])
    for s in range(1, max_sp + 1):
        add(top_rows[: min(s, len(top_rows))], top_cols[: min(s, len(top_cols))])
    # Include pure supports around best scalar payoff cells.
    flat_order = np.argsort(C.ravel())[::-1]
    for idx in flat_order[: min(len(flat_order), max(10, count // 4))]:
        i, j = np.unravel_index(int(idx), C.shape)
        add([i], [j])

    # Random score-biased support pairs.
    attempts = 0
    while len(pairs) < count and attempts < 10 * count:
        attempts += 1
        sp = int(rng.integers(1, min(game.m, max_sp) + 1))
        sq = int(rng.integers(1, min(game.k, max_sp) + 1))
        rows = rng.choice(game.m, size=sp, replace=False, p=row_prob)
        cols = rng.choice(game.k, size=sq, replace=False, p=col_prob)
        add(rows, cols)

    return pairs[:count]

def polish_start(
    objective: Callable[[Array], float],
    x0: Array,
    bounds: List[Tuple[float, float]],
    maxiter: int,
) -> Optional[Array]:
    if minimize is None or len(bounds) == 0:
        return None
    try:
        res = minimize(
            objective,
            np.clip(np.asarray(x0, dtype=float), 0.0, 1.0),
            method="Powell",
            bounds=bounds,
            options={"maxiter": int(maxiter), "xtol": 1e-10, "ftol": 1e-10, "disp": False},
        )
        if np.all(np.isfinite(res.x)):
            return np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
    except Exception:
        return None
    return None


@dataclass
class SolveOptions:
    weight: Tuple[float, float] = (0.5, 0.5)
    method: str = "hybrid"  # hybrid | de | shgo | random
    seed: int = 12345
    maxiter: int = 600
    popsize: int = 18
    polish_iter: int = 500
    random_candidates: int = 256
    support_candidates: int = 256
    shgo_n: int = 96
    shgo_iters: int = 2
    shgo_dim_limit: int = 8
    full_dim_limit: int = 12
    support_searches: int = 24
    max_support: int = 4
    support_maxiter: int = 120
    polish_top_k: int = 10
    pareto_tol: float = 1e-10
    verbose: bool = False
    warm_start_profiles: Optional[Sequence[Tuple[Sequence[float], Sequence[float]]]] = field(default=None, repr=False)


def solve_optimin(U1: Sequence[Sequence[float]], U2: Sequence[Sequence[float]], options: SolveOptions) -> Dict[str, object]:
    w1, w2 = options.weight
    if w1 <= 0 or w2 <= 0:
        raise ValueError("Both scalarization weights must be positive")
    s = w1 + w2
    weight = (w1 / s, w2 / s)

    rng = np.random.default_rng(options.seed)
    game = Game2P.from_matrices(U1, U2)
    dim = max(0, game.m - 1) + max(0, game.k - 1)
    bounds = [(0.0, 1.0)] * dim
    objective = make_objective(game, weight)
    store = CandidateStore(game, weight)

    t0 = time.time()
    add_baseline_candidates(
        store,
        rng=rng,
        random_candidates=options.random_candidates,
        support_candidates=options.support_candidates,
    )
    if options.warm_start_profiles:
        P_warm: List[Sequence[float]] = []
        Q_warm: List[Sequence[float]] = []
        for p0, q0 in options.warm_start_profiles:
            P_warm.append(p0)
            Q_warm.append(q0)
        if P_warm:
            store.add_batch(P_warm, Q_warm, source="warm-start")

    def add_x(x: Sequence[float], source: str) -> Optional[Candidate]:
        p, q = unpack_profile(x, game.m, game.k)
        return store.add(p, q, source=source)

    optimizer_messages: List[str] = []

    if dim == 0:
        pass
    else:
        use_shgo = options.method in {"hybrid", "shgo"} and shgo is not None and dim <= options.shgo_dim_limit
        use_de = options.method in {"hybrid", "de"} and differential_evolution is not None and dim <= options.full_dim_limit

        if options.method == "shgo" and shgo is None:
            optimizer_messages.append("shgo skipped: browser-optimized build imports only differential_evolution and minimize")

        if use_shgo:
            try:
                res = shgo(
                    objective,
                    bounds,
                    n=int(options.shgo_n),
                    iters=int(options.shgo_iters),
                    sampling_method="simplicial",
                    options={"ftol": 1e-10},
                )
                if np.all(np.isfinite(res.x)):
                    add_x(res.x, source="shgo")
                    optimizer_messages.append(f"shgo: fun={float(res.fun):.12g}, success={bool(res.success)}")
                if hasattr(res, "xl") and res.xl is not None:
                    for x in np.asarray(res.xl)[:20]:
                        add_x(x, source="shgo-local")
            except Exception as exc:
                optimizer_messages.append(f"shgo failed: {exc}")

        if use_de:
            try:
                res = differential_evolution(
                    objective,
                    bounds,
                    maxiter=int(options.maxiter),
                    popsize=int(options.popsize),
                    tol=1e-8,
                    atol=1e-10,
                    seed=int(options.seed),
                    polish=False,
                    updating="immediate",
                    workers=1,
                )
                if np.all(np.isfinite(res.x)):
                    add_x(res.x, source="differential-evolution")
                    optimizer_messages.append(f"de: fun={float(res.fun):.12g}, success={bool(res.success)}")
            except Exception as exc:
                optimizer_messages.append(f"differential_evolution failed: {exc}")

        # Support-restricted global searches. These are important for larger games:
        # the profile is restricted to a small support, but the performance oracle
        # still checks deviations against every pure action in the full game.
        if options.method in {"hybrid", "de"} and differential_evolution is not None and options.support_searches > 0:
            support_pairs = choose_support_pairs(
                game,
                weight,
                rng=rng,
                count=int(options.support_searches),
                max_support=int(options.max_support),
            )
            for sidx, (rows, cols) in enumerate(support_pairs, start=1):
                sdim = max(0, len(rows) - 1) + max(0, len(cols) - 1)
                if sdim == 0:
                    p = np.zeros(game.m, dtype=float); p[list(rows)] = 1.0
                    q = np.zeros(game.k, dtype=float); q[list(cols)] = 1.0
                    store.add(p, q, source=f"support-pure-{sidx}")
                    continue
                sbounds = [(0.0, 1.0)] * sdim
                sobj = make_supported_objective(game, weight, rows, cols)
                try:
                    res = differential_evolution(
                        sobj,
                        sbounds,
                        maxiter=int(options.support_maxiter),
                        popsize=max(6, min(12, int(options.popsize))),
                        tol=1e-8,
                        atol=1e-10,
                        seed=int(options.seed + 1009 * sidx),
                        polish=False,
                        updating="immediate",
                        workers=1,
                    )
                    if np.all(np.isfinite(res.x)):
                        p, q = unpack_supported_profile(res.x, game.m, game.k, rows, cols)
                        store.add(p, q, source=f"support-de-{sidx}")
                        x_polished = polish_start(sobj, res.x, sbounds, maxiter=max(80, options.polish_iter // 2))
                        if x_polished is not None:
                            p, q = unpack_supported_profile(x_polished, game.m, game.k, rows, cols)
                            store.add(p, q, source=f"support-polish-{sidx}")
                except Exception as exc:
                    if options.verbose:
                        optimizer_messages.append(f"support search {sidx} failed: {exc}")

        # Local polishing in the full-dimensional parametrisation. For large games,
        # this is intentionally skipped; support-polishing above is much cheaper.
        if dim <= options.full_dim_limit:
            top_for_polish = sorted(store.candidates, key=lambda c: c.scalar, reverse=True)[: min(max(0, int(options.polish_top_k)), len(store.candidates))]
            forced_polish = [c for c in store.candidates if c.source in {"uniform", "warm-start"}]
            seen_polish = set()
            combined_for_polish: List[Candidate] = []
            for c in top_for_polish + forced_polish:
                key = store._key(np.asarray(c.p, dtype=float), np.asarray(c.q, dtype=float))
                if key not in seen_polish:
                    seen_polish.add(key)
                    combined_for_polish.append(c)
            top_for_polish = combined_for_polish
            for rank, cand in enumerate(top_for_polish):
                x0 = pack_profile(cand.p, cand.q)
                x_polished = polish_start(objective, x0, bounds, maxiter=options.polish_iter)
                if x_polished is not None:
                    add_x(x_polished, source=f"polish-{rank+1}")

    best = store.best()
    front = pareto_frontier(store.candidates, tol=options.pareto_tol)
    best_is_front = all(not dominates(c.pi, best.pi, tol=options.pareto_tol) for c in store.candidates if c is not best)

    return {
        "best": best.compact_dict(),
        "frontier": [c.compact_dict() for c in front],
        "num_candidates": len(store.candidates),
        "num_frontier": len(front),
        "best_is_candidate_pareto_undominated": bool(best_is_front),
        "weight": [float(weight[0]), float(weight[1])],
        "method": options.method,
        "dimension": dim,
        "elapsed_seconds": time.time() - t0,
        "optimizer_messages": optimizer_messages,
    }


def default_weight_grid_2p(n: int) -> List[Tuple[float, float]]:
    """Default sweep grid [(1-alpha, alpha)] for alpha in [0.05, 0.95]."""
    n = max(1, int(n))
    alphas = np.linspace(0.05, 0.95, n) if n > 1 else np.array([0.5])
    return [(float(1.0 - a), float(a)) for a in alphas]


def parse_sweep_weights_2p(text: Optional[str], default_n: int = 11) -> List[Tuple[float, float]]:
    """
    Parse a two-player sweep specification.

    Accepted compact forms:
      * "0.1,0.5,0.9" means alpha values, converted to (1-alpha, alpha).
      * "0.9:0.1,0.5:0.5,0.1:0.9" means explicit weight pairs.
    """
    if text is None or not str(text).strip():
        return default_weight_grid_2p(default_n)
    raw = str(text).strip()
    tokens = [t.strip() for t in raw.replace(";", ",").split(",") if t.strip()]
    weights: List[Tuple[float, float]] = []
    if any(":" in t for t in tokens):
        for t in tokens:
            if ":" not in t:
                raise ValueError("explicit sweep weights must use W1:W2 pairs")
            a, b = t.split(":", 1)
            w1, w2 = float(a), float(b)
            if w1 <= 0.0 or w2 <= 0.0:
                raise ValueError("sweep weights must be positive")
            s = w1 + w2
            weights.append((w1 / s, w2 / s))
    else:
        for t in tokens:
            alpha = float(t)
            if not (0.0 < alpha < 1.0):
                raise ValueError("alpha sweep entries must lie in (0, 1)")
            weights.append((float(1.0 - alpha), float(alpha)))
    return weights


def _candidate_from_compact_dict(d: Dict[str, object], source_suffix: str = "") -> Candidate:
    src = str(d.get("source", "sweep")) + source_suffix
    return Candidate(
        p=[float(v) for v in d["p"]],
        q=[float(v) for v in d["q"]],
        u=(float(d["u"][0]), float(d["u"][1])),
        pi=(float(d["pi"][0]), float(d["pi"][1])),
        scalar=float(d.get("scalar", 0.0)),
        source=src,
    )


def frontier_sweep(
    U1: Sequence[Sequence[float]],
    U2: Sequence[Sequence[float]],
    weights_grid: Optional[Sequence[Tuple[float, float]]] = None,
    options: Optional[SolveOptions] = None,
) -> Dict[str, object]:
    """
    Solve a grid of positive scalarizations and Pareto-filter their union.

    Warm starts are carried forward: profiles found at earlier weights are added
    to the seed pool for later weights, which is useful in browser runs where DE
    budgets are intentionally modest.
    """
    base = options if options is not None else SolveOptions()
    weights = list(weights_grid) if weights_grid is not None else default_weight_grid_2p(11)
    by_weight: Dict[str, Dict[str, object]] = {}
    union: List[Candidate] = []
    warm: List[Tuple[Sequence[float], Sequence[float]]] = []
    elapsed0 = time.time()

    # Explicitly include externally supplied seeds in the final sweep pool.
    # In browser use these are exact Nash equilibria from support enumeration.
    if base.warm_start_profiles:
        seed_game = Game2P.from_matrices(U1, U2)
        seed_store = CandidateStore(seed_game, (0.5, 0.5))
        for p0, q0 in base.warm_start_profiles:
            cand = seed_store.add(p0, q0, source="warm-start")
            if cand is not None:
                union.append(cand)
                warm.append((cand.p, cand.q))

    for idx, w in enumerate(weights):
        opts = replace(
            base,
            weight=(float(w[0]), float(w[1])),
            seed=int(base.seed) + 104729 * idx,
            warm_start_profiles=list(warm) + list(base.warm_start_profiles or []),
        )
        result = solve_optimin(U1, U2, opts)
        key = f"{result['weight'][0]:.12g},{result['weight'][1]:.12g}"
        by_weight[key] = result

        best = result.get("best")
        if isinstance(best, dict):
            union.append(_candidate_from_compact_dict(best, source_suffix=f"@{key}"))
            warm.append((best["p"], best["q"]))
        for item in result.get("frontier", []) or []:
            if isinstance(item, dict):
                union.append(_candidate_from_compact_dict(item, source_suffix=f"@{key}"))
                warm.append((item["p"], item["q"]))

        # Keep the carried-forward warm set compact.
        seen = set()
        compact_warm: List[Tuple[Sequence[float], Sequence[float]]] = []
        for p0, q0 in warm:
            key_w = (tuple(np.round(np.asarray(p0, dtype=float), 12)), tuple(np.round(np.asarray(q0, dtype=float), 12)))
            if key_w not in seen:
                seen.add(key_w)
                compact_warm.append((p0, q0))
        warm = compact_warm[-64:]

    # Deduplicate the union by profile before the final Pareto pass.
    seen_union = set()
    unique_union: List[Candidate] = []
    for c in union:
        key = (tuple(np.round(np.asarray(c.p, dtype=float), 12)), tuple(np.round(np.asarray(c.q, dtype=float), 12)))
        if key not in seen_union:
            seen_union.add(key)
            unique_union.append(c)
    front = pareto_frontier_2d(unique_union, tol=base.pareto_tol)
    best = max(unique_union, key=lambda c: c.scalar) if unique_union else None

    return {
        "frontier": [c.compact_dict() for c in front],
        "by_weight": by_weight,
        "weights_grid": [[float(a), float(b)] for a, b in weights],
        "num_candidates_union": len(unique_union),
        "num_frontier": len(front),
        "best": None if best is None else best.compact_dict(),
        "method": f"frontier_sweep/{base.method}",
        "elapsed_seconds": time.time() - elapsed0,
    }


def print_sweep_result(result: Dict[str, object], frontier_limit: int = 20) -> None:
    print("Weight-sweep candidate Pareto frontier")
    print(f"  weights solved: {len(result.get('weights_grid', []))}")
    print(f"  union candidates: {result.get('num_candidates_union')}   frontier size: {result.get('num_frontier')}")
    print(f"  elapsed seconds: {float(result.get('elapsed_seconds', 0.0)):.6g}")
    frontier = result.get("frontier") or []
    if frontier:
        print(f"\nCandidate Pareto frontier, first {min(frontier_limit, len(frontier))} by pi1 desc:")
        for idx, c in enumerate(frontier[:frontier_limit], start=1):
            print(
                f"  #{idx}: pi={fmt_pair(tuple(c['pi']))} "
                f"u={fmt_pair(tuple(c['u']))} source={c['source']} "
                f"p={fmt_vec(c['p'], digits=6)} q={fmt_vec(c['q'], digits=6)}"
            )


# ---------------------------------------------------------------------------
# Built-in examples and CLI
# ---------------------------------------------------------------------------


def built_in_game(name: str) -> Tuple[List[List[float]], List[List[float]]]:
    games: Dict[str, Tuple[List[List[float]], List[List[float]]]] = {
        "aumann": (
            [[1, 0], [0, 1]],
            [[0, 1], [3, 0]],
        ),
        "difference": (
            [[11, 2], [10, 2]],
            [[1, 5], [5, 1]],
        ),
        "chicken": (
            [[0, 7], [2, 6]],
            [[0, 2], [7, 6]],
        ),
        "stag": (
            [[4, 1], [2, 3]],
            [[4, 2], [1, 3]],
        ),
        "pd": (
            [[3, 0], [5, 1]],
            [[3, 5], [0, 1]],
        ),
        "matching": (
            [[1, -1], [-1, 1]],
            [[-1, 1], [1, -1]],
        ),
        "illustrative3x3": (
            [[100, 100, 0], [105, 95, 0], [0, 210, 5]],
            [[100, 105, 0], [100, 95, 210], [0, 0, 5]],
        ),
    }
    if name not in games:
        raise ValueError(f"unknown built-in game {name!r}; choices: {', '.join(sorted(games))}")
    return games[name]


def create_travelers_dilemma(size: int, reward: int) -> Tuple[List[List[float]], List[List[float]]]:
    def h(i: int, j: int) -> int:
        return min(i + 2, j + 2) + reward * (1 if j > i else (-1 if j < i else 0))

    def g(i: int, j: int) -> int:
        return min(i + 2, j + 2) + reward * (1 if i > j else (-1 if i < j else 0))

    U1 = [[h(i, j) for j in range(size)] for i in range(size)]
    U2 = [[g(i, j) for j in range(size)] for i in range(size)]
    return U1, U2


def load_game_json(path: str) -> Tuple[List[List[float]], List[List[float]]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "U1" not in data or "U2" not in data:
        raise ValueError("JSON game must contain keys 'U1' and 'U2'")
    return data["U1"], data["U2"]


def print_result(result: Dict[str, object], frontier_limit: int = 10) -> None:
    best = result["best"]
    assert isinstance(best, dict)
    print("Best scalarized optimin candidate")
    print(f"  method: {result['method']}   dimension: {result['dimension']}   weight: {result['weight']}")
    print(f"  candidate count: {result['num_candidates']}   candidate Pareto front size: {result['num_frontier']}")
    print(f"  candidate-Pareto-undominated: {result['best_is_candidate_pareto_undominated']}")
    print(f"  p:  {fmt_vec(best['p'])}")
    print(f"  q:  {fmt_vec(best['q'])}")
    print(f"  u:  {fmt_pair(tuple(best['u']))}")
    print(f"  pi: {fmt_pair(tuple(best['pi']))}")
    print(f"  weighted pi: {float(best['scalar']):.12g}   source: {best['source']}")
    messages = result.get("optimizer_messages") or []
    for msg in messages:
        print(f"  optimizer: {msg}")

    frontier = result.get("frontier") or []
    if frontier:
        print(f"\nCandidate Pareto frontier, first {min(frontier_limit, len(frontier))} by pi1 desc:")
        for idx, c in enumerate(frontier[:frontier_limit], start=1):
            print(
                f"  #{idx}: pi={fmt_pair(tuple(c['pi']))} "
                f"u={fmt_pair(tuple(c['u']))} source={c['source']} "
                f"p={fmt_vec(c['p'], digits=6)} q={fmt_vec(c['q'], digits=6)}"
            )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Find a numerical true optimin candidate in a two-player finite game.")
    parser.add_argument("--game-json", type=str, default=None, help="Path to JSON with keys U1 and U2")
    parser.add_argument("--example", type=str, default="chicken", help="Built-in game if --game-json is omitted")
    parser.add_argument("--travelers", nargs=2, metavar=("SIZE", "REWARD"), help="Use Traveler's Dilemma instead of --example")
    parser.add_argument("--weights", type=float, nargs=2, default=(0.5, 0.5), metavar=("W1", "W2"))
    parser.add_argument("--method", choices=["hybrid", "de", "shgo", "random"], default="hybrid")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--maxiter", type=int, default=600, help="Differential evolution iterations")
    parser.add_argument("--popsize", type=int, default=18, help="Differential evolution population size multiplier")
    parser.add_argument("--polish-iter", type=int, default=500, help="Powell polishing iterations per start")
    parser.add_argument("--random-candidates", type=int, default=256)
    parser.add_argument("--support-candidates", type=int, default=256)
    parser.add_argument("--shgo-n", type=int, default=96)
    parser.add_argument("--shgo-iters", type=int, default=2)
    parser.add_argument("--shgo-dim-limit", type=int, default=8)
    parser.add_argument("--full-dim-limit", type=int, default=12, help="Skip full-dimensional DE/Powell above this dimension")
    parser.add_argument("--support-searches", type=int, default=24, help="Number of small-support global searches")
    parser.add_argument("--max-support", type=int, default=4, help="Largest support size per player in support searches")
    parser.add_argument("--support-maxiter", type=int, default=120, help="DE iterations for each support search")
    parser.add_argument("--polish-top-k", type=int, default=10, help="Number of top candidates to Powell-polish")
    parser.add_argument("--pareto-tol", type=float, default=1e-10)
    parser.add_argument("--frontier-sweep", type=int, default=0, help="Solve this many weight-grid points instead of one scalarization")
    parser.add_argument("--sweep-weights", type=str, default=None, help="Comma alpha list (0.1,0.5,0.9) or W1:W2 pairs for --frontier-sweep")
    parser.add_argument("--frontier-limit", type=int, default=10)
    parser.add_argument("--json-out", type=str, default=None, help="Optional output JSON path")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.game_json:
        U1, U2 = load_game_json(args.game_json)
    elif args.travelers:
        size, reward = int(args.travelers[0]), int(args.travelers[1])
        U1, U2 = create_travelers_dilemma(size, reward)
    else:
        U1, U2 = built_in_game(args.example)

    options = SolveOptions(
        weight=(float(args.weights[0]), float(args.weights[1])),
        method=args.method,
        seed=int(args.seed),
        maxiter=int(args.maxiter),
        popsize=int(args.popsize),
        polish_iter=int(args.polish_iter),
        random_candidates=int(args.random_candidates),
        support_candidates=int(args.support_candidates),
        shgo_n=int(args.shgo_n),
        shgo_iters=int(args.shgo_iters),
        shgo_dim_limit=int(args.shgo_dim_limit),
        full_dim_limit=int(args.full_dim_limit),
        support_searches=int(args.support_searches),
        max_support=int(args.max_support),
        support_maxiter=int(args.support_maxiter),
        polish_top_k=int(args.polish_top_k),
        pareto_tol=float(args.pareto_tol),
    )
    if int(args.frontier_sweep) > 0 or args.sweep_weights:
        weights_grid = parse_sweep_weights_2p(args.sweep_weights, default_n=max(1, int(args.frontier_sweep) or 11))
        result = frontier_sweep(U1, U2, weights_grid=weights_grid, options=options)
        print_sweep_result(result, frontier_limit=int(args.frontier_limit))
    else:
        result = solve_optimin(U1, U2, options)
        print_result(result, frontier_limit=int(args.frontier_limit))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nWrote JSON result to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
