#!/usr/bin/env python3
"""
optimin_numerical_nplayer.py

Numerical search for a genuine optimin point in a finite n-player game, allowing
mixed strategies.  The key point is that candidate profiles are scored with the
exact optimin performance function from the definition:

    pi_i(p) = inf_{p'_{-i} in B_{-i}(p)} u_i(p_i, p'_{-i})

where B_j(p) contains player j's status-quo mixed strategy and all of j's
strictly profitable unilateral mixed deviations from p.

The search itself is continuous, not grid based.  It maximizes
one positive weighted scalarization of the performance vector,

    sum_i w_i pi_i(p),  with w_i > 0.

Any global maximizer of this scalarized problem is Pareto-undominated in pi-space
and is therefore an optimin point.  Because general n-player mixed-strategy
optimization is nonconvex, the script uses numerical global optimization and an
optional dominance-search check rather than a formal algebraic proof.

Usage from Python
-----------------
    from optimin_numerical_nplayer import find_true_optimin, print_result

    U1 = [[0, 7], [2, 6]]
    U2 = [[0, 2], [7, 6]]
    result = find_true_optimin([U1, U2], seed=123)
    print_result(result)

Usage from command line
-----------------------
    python optimin_numerical_nplayer.py --game game.json --seed 123

The JSON file may be either:
    [U1, U2, ..., Um]
or:
    {"payoffs": [U1, U2, ..., Um], "labels": [[...], ...]}

Each Ui must be an m-dimensional rectangular array with common shape
(n_actions_player_1, ..., n_actions_player_m).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import differential_evolution, minimize


ArrayLike = Any


# ---------------------------------------------------------------------------
# Basic Pareto helpers
# ---------------------------------------------------------------------------


def pareto_dominates(a: Sequence[float], b: Sequence[float], tol: float = 1e-9) -> bool:
    """True iff a Pareto-dominates b, using weak >= and one strict >."""
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    return bool(np.all(aa >= bb - tol) and np.any(aa > bb + tol))


def pareto_front_indices(values: Sequence[Sequence[float]], tol: float = 1e-9) -> List[int]:
    """Indices of Pareto-undominated rows in values."""
    vals = [np.asarray(v, dtype=float) for v in values]
    keep: List[int] = []
    for i, vi in enumerate(vals):
        if not any(j != i and pareto_dominates(vj, vi, tol=tol) for j, vj in enumerate(vals)):
            keep.append(i)
    return keep


# ---------------------------------------------------------------------------
# Simplex parameterization: [0,1]^(n-1) -> Delta_n via stick breaking
# ---------------------------------------------------------------------------


def simplex_variable_count(n_actions: Sequence[int]) -> int:
    return int(sum(max(0, n - 1) for n in n_actions))


def vector_to_profile(x: Sequence[float], n_actions: Sequence[int]) -> List[np.ndarray]:
    """
    Convert a vector in [0,1]^D to one mixed strategy per player.

    For each player with n actions, n-1 stick-breaking variables are used:
        p_0 = y_0
        p_1 = (1-y_0)y_1
        ...
        p_{n-1} = remaining stick
    This covers the whole simplex, including pure strategies at the boundary.
    """
    x_arr = np.asarray(x, dtype=float)
    out: List[np.ndarray] = []
    pos = 0
    for n in n_actions:
        n = int(n)
        if n <= 0:
            raise ValueError("Each player must have at least one action.")
        if n == 1:
            out.append(np.ones(1, dtype=float))
            continue
        probs = np.zeros(n, dtype=float)
        remaining = 1.0
        for k in range(n - 1):
            y = float(np.clip(x_arr[pos], 0.0, 1.0))
            pos += 1
            probs[k] = remaining * y
            remaining -= probs[k]
            # Avoid tiny negative values from floating-point arithmetic.
            if remaining < 0.0 and remaining > -1e-14:
                remaining = 0.0
        probs[-1] = max(0.0, remaining)
        s = float(probs.sum())
        if s <= 0.0:
            probs[-1] = 1.0
        elif abs(s - 1.0) > 1e-12:
            probs /= s
        out.append(probs)
    return out


def profile_to_vector(profile: Sequence[Sequence[float]]) -> np.ndarray:
    """One inverse stick-breaking representation for a mixed profile."""
    xs: List[float] = []
    for probs_raw in profile:
        probs = np.asarray(probs_raw, dtype=float)
        if probs.ndim != 1:
            raise ValueError("Each strategy must be a one-dimensional probability vector.")
        n = probs.size
        if n == 1:
            continue
        total = float(probs.sum())
        if total <= 0.0:
            raise ValueError("Strategy probabilities must sum to a positive value.")
        probs = probs / total
        remaining = 1.0
        for k in range(n - 1):
            if remaining <= 1e-15:
                xs.append(0.0)
            else:
                xs.append(float(np.clip(probs[k] / remaining, 0.0, 1.0)))
            remaining -= probs[k]
            if remaining < 0.0 and remaining > -1e-14:
                remaining = 0.0
    return np.asarray(xs, dtype=float)


def vectors_to_profile_batch(vectors: Sequence[Sequence[float]], n_actions: Sequence[int]) -> List[np.ndarray]:
    """Convert many stick-breaking vectors to player-major strategy arrays."""
    vectors_list = [np.asarray(x, dtype=float) for x in vectors]
    if not vectors_list:
        return [np.zeros((0, int(n)), dtype=float) for n in n_actions]
    profiles = [vector_to_profile(x, n_actions) for x in vectors_list]
    return [np.vstack([p[i] for p in profiles]) for i in range(len(n_actions))]


def pure_profile_to_mixed(actions: Sequence[int], n_actions: Sequence[int]) -> List[np.ndarray]:
    p: List[np.ndarray] = []
    for a, n in zip(actions, n_actions):
        v = np.zeros(int(n), dtype=float)
        v[int(a)] = 1.0
        p.append(v)
    return p


# ---------------------------------------------------------------------------
# Two-player lower convex hull for exact pi in the 2-player case
# ---------------------------------------------------------------------------


@dataclass
class LowerHullFloat:
    xs: np.ndarray
    ys: np.ndarray
    suffix_min_y: np.ndarray

    def min_y_ge(self, threshold: float) -> float:
        if self.xs.size == 0:
            return math.inf
        xs = self.xs
        ys = self.ys
        i = int(np.searchsorted(xs, threshold, side="left"))
        if i <= 0:
            y_at = float(ys[0])
        elif i >= xs.size:
            y_at = float(ys[-1])
        else:
            x1, y1 = float(xs[i - 1]), float(ys[i - 1])
            x2, y2 = float(xs[i]), float(ys[i])
            if abs(x2 - x1) <= 1e-15:
                y_at = min(y1, y2)
            else:
                y_at = y1 + (y2 - y1) * (threshold - x1) / (x2 - x1)
        y_right = float(self.suffix_min_y[i]) if i < xs.size else float(ys[-1])
        return min(y_at, y_right)


def _cross(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def build_lower_hull(points: Sequence[Tuple[float, float]], tol: float = 1e-12) -> LowerHullFloat:
    """Lower convex hull of points (x, y), keeping the smallest y for duplicate x."""
    if not points:
        return LowerHullFloat(np.array([]), np.array([]), np.array([]))

    pts = sorted((float(x), float(y)) for x, y in points)

    # Compress nearly identical x-values by keeping the smallest y.
    compressed: List[Tuple[float, float]] = []
    i = 0
    while i < len(pts):
        x = pts[i][0]
        y = pts[i][1]
        j = i + 1
        while j < len(pts) and abs(pts[j][0] - x) <= tol:
            y = min(y, pts[j][1])
            j += 1
        compressed.append((x, y))
        i = j

    hull: List[Tuple[float, float]] = []
    for p in compressed:
        while len(hull) >= 2 and _cross(hull[-2], hull[-1], p) <= tol:
            hull.pop()
        hull.append(p)

    xs = np.asarray([p[0] for p in hull], dtype=float)
    ys = np.asarray([p[1] for p in hull], dtype=float)
    suffix = ys.copy()
    for k in range(len(suffix) - 2, -1, -1):
        suffix[k] = min(suffix[k], suffix[k + 1])
    return LowerHullFloat(xs=xs, ys=ys, suffix_min_y=suffix)


# ---------------------------------------------------------------------------
# Game and exact performance oracle
# ---------------------------------------------------------------------------


@dataclass
class GameN:
    """Finite n-player normal-form game in mixed extension."""

    U: List[np.ndarray]
    n_actions: List[int]
    m: int
    payoff_min: float = 0.0
    payoff_max: float = 0.0
    _moved_U: List[np.ndarray] = field(default_factory=list, repr=False)

    @staticmethod
    def from_payoffs(payoffs: Sequence[ArrayLike]) -> "GameN":
        if not isinstance(payoffs, Sequence) or len(payoffs) == 0:
            raise ValueError("payoffs must be a nonempty sequence [U1, ..., Um].")
        arrays = [np.asarray(u, dtype=float) for u in payoffs]
        base_shape = arrays[0].shape
        if len(base_shape) != len(arrays):
            raise ValueError(
                "For an m-player game, each payoff tensor must be m-dimensional. "
                f"Got {len(arrays)} payoff tensors with tensor shape {base_shape}."
            )
        for idx, arr in enumerate(arrays):
            if arr.shape != base_shape:
                raise ValueError(
                    f"All payoff tensors must have the same shape. U1 has {base_shape}, "
                    f"but U{idx + 1} has {arr.shape}."
                )
        if any(n <= 0 for n in base_shape):
            raise ValueError("Every player must have at least one action.")
        all_values = np.concatenate([arr.ravel() for arr in arrays])
        moved = [np.moveaxis(arr, i, 0) for i, arr in enumerate(arrays)]
        return GameN(
            U=arrays,
            n_actions=[int(n) for n in base_shape],
            m=len(arrays),
            payoff_min=float(np.min(all_values)),
            payoff_max=float(np.max(all_values)),
            _moved_U=moved,
        )

    def validate_profile(self, p: Sequence[Sequence[float]], tol: float = 1e-8) -> List[np.ndarray]:
        if len(p) != self.m:
            raise ValueError(f"profile must contain {self.m} player strategies.")
        out: List[np.ndarray] = []
        for i, probs_raw in enumerate(p):
            probs = np.asarray(probs_raw, dtype=float)
            if probs.ndim != 1 or probs.size != self.n_actions[i]:
                raise ValueError(
                    f"Player {i + 1}'s strategy must have length {self.n_actions[i]}."
                )
            if np.any(probs < -tol):
                raise ValueError("Strategy probabilities must be nonnegative.")
            probs = np.maximum(probs, 0.0)
            s = float(probs.sum())
            if abs(s - 1.0) > tol:
                if s <= 0.0:
                    raise ValueError("Strategy probabilities must sum to one.")
                probs = probs / s
            out.append(probs)
        return out

    def expected_utilities(self, profile: Sequence[Sequence[float]]) -> np.ndarray:
        p = self.validate_profile(profile)
        values = np.zeros(self.m, dtype=float)
        for i in range(self.m):
            arr = self.U[i]
            # Contract each original axis, always axis 0 after prior contractions.
            val: Any = arr
            for k in range(self.m):
                val = np.tensordot(p[k], val, axes=([0], [0]))
            values[i] = float(val)
        return values

    def validate_profile_batch(self, profiles_by_player: Sequence[Sequence[Sequence[float]]], tol: float = 1e-8) -> List[np.ndarray]:
        """
        Validate a batch represented as [P_0, ..., P_{m-1}], where each P_i has
        shape (N, n_actions_i).  Rows are normalized defensively.
        """
        if len(profiles_by_player) != self.m:
            raise ValueError(f"profile batch must contain {self.m} player arrays")
        out: List[np.ndarray] = []
        N: Optional[int] = None
        for i, raw in enumerate(profiles_by_player):
            arr = np.asarray(raw, dtype=float).copy()
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim != 2 or arr.shape[1] != self.n_actions[i]:
                raise ValueError(f"player {i + 1} batch must have shape (N, {self.n_actions[i]})")
            if N is None:
                N = int(arr.shape[0])
            elif int(arr.shape[0]) != N:
                raise ValueError("all player batches must contain the same number of profiles")
            if np.any(arr < -tol):
                raise ValueError("strategy batch contains negative probabilities")
            arr = np.maximum(arr, 0.0)
            sums = np.sum(arr, axis=1)
            if np.any(sums <= tol):
                raise ValueError("a strategy in the batch sums to zero")
            arr /= sums[:, None]
            out.append(arr)
        return out

    def expected_utilities_batch(self, profiles_by_player: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
        """Expected utilities for a batch of profiles."""
        P = self.validate_profile_batch(profiles_by_player)
        N = P[0].shape[0]
        values = np.zeros((N, self.m), dtype=float)
        # Dynamic einsum is fast for the small action tensors targeted here.
        letters = "abcdefghijklmnopqrstuvwxy"  # reserve z for the batch axis
        if self.m <= len(letters):
            axes = letters[: self.m]
            batch = "z"
            player_terms = [batch + axes[i] for i in range(self.m)]
            expr = axes + "," + ",".join(player_terms) + "->" + batch
            for i in range(self.m):
                values[:, i] = np.einsum(expr, self.U[i], *P, optimize=True)
        else:  # pragma: no cover - finite games this large are outside the intended regime
            for n in range(N):
                values[n, :] = self.expected_utilities([P[i][n] for i in range(self.m)])
        return values

    def _M_for_player(self, j: int, p: Sequence[np.ndarray]) -> np.ndarray:
        """
        M_j[s] = u_j(e_s, p_-j), i.e. j's payoff from each pure action against
        the other players' current mixed strategies.
        """
        arr = self._moved_U[j] if self._moved_U else np.moveaxis(self.U[j], j, 0)  # shape: (n_j, other axes in original order)
        val: Any = arr
        for k in range(self.m):
            if k == j:
                continue
            # After moving j to the front and then contracting in original order,
            # the next uncontracted non-j axis is always position 1.
            val = np.tensordot(val, p[k], axes=([1], [0]))
        return np.asarray(val, dtype=float)

    def deviation_payoffs_all(self, profile: Sequence[Sequence[float]]) -> Tuple[List[np.ndarray], np.ndarray]:
        p = self.validate_profile(profile)
        M: List[np.ndarray] = []
        u = np.zeros(self.m, dtype=float)
        for j in range(self.m):
            Mj = self._M_for_player(j, p)
            M.append(Mj)
            u[j] = float(np.dot(p[j], Mj))
        return M, u

    def _i_slice(self, i: int, p: Sequence[np.ndarray], opp_order: Sequence[int]) -> np.ndarray:
        """
        Table T(s_-i) = u_i(p_i, s_-i), with axes ordered by opp_order.
        """
        arr = self._moved_U[i] if self._moved_U else np.moveaxis(self.U[i], i, 0)
        val: Any = np.tensordot(p[i], arr, axes=([0], [0]))
        others = [k for k in range(self.m) if k != i]
        if len(others) >= 2:
            perm = [others.index(k) for k in opp_order]
            if perm != list(range(len(perm))):
                val = np.transpose(val, axes=perm)
        return np.asarray(val, dtype=float)

    @staticmethod
    def _contract_axis(table: np.ndarray, order_now: Sequence[int], j: int, qj: np.ndarray) -> Tuple[np.ndarray, List[int]]:
        pos = list(order_now).index(j)
        new_table = np.tensordot(table, qj, axes=([pos], [0]))
        new_order = list(order_now[:pos]) + list(order_now[pos + 1 :])
        return np.asarray(new_table, dtype=float), new_order

    def _extremes_for_deviator(
        self,
        j: int,
        p: Sequence[np.ndarray],
        Mj: np.ndarray,
        tj: float,
        *,
        strict_tol: float,
    ) -> List[np.ndarray]:
        """
        Extreme candidates for B_j(p), using the same logic as the exact
        Fraction implementation, evaluated numerically:

        If j has no strictly profitable deviation, B_j(p) = {p_j}.
        Otherwise, inf over strict profitable deviations equals min over the
        closure {q in Delta_j : M_j · q >= t_j}, plus the status quo p_j.
        Extreme points of this half-simplex are pure high actions and 2-support
        high/low threshold mixtures.
        """
        if float(np.max(Mj)) <= float(tj) + strict_tol:
            return [np.asarray(p[j], dtype=float).copy()]

        nj = self.n_actions[j]
        E: List[np.ndarray] = [np.asarray(p[j], dtype=float).copy()]
        highs = [s for s, v in enumerate(Mj) if float(v) >= float(tj) - strict_tol]
        lows = [s for s, v in enumerate(Mj) if float(v) < float(tj) - strict_tol]

        for h in highs:
            v = np.zeros(nj, dtype=float)
            v[h] = 1.0
            E.append(v)

        for h in highs:
            for l in lows:
                denom = float(Mj[h] - Mj[l])
                if abs(denom) <= 1e-15:
                    continue
                lam = float((tj - Mj[l]) / denom)
                if strict_tol < lam < 1.0 - strict_tol:
                    v = np.zeros(nj, dtype=float)
                    v[h] = lam
                    v[l] = 1.0 - lam
                    E.append(v)

        # Deduplicate with rounding. This is only for speed; it does not change
        # the mathematical candidate set at normal tolerances.
        seen = set()
        out: List[np.ndarray] = []
        for v in E:
            vv = np.maximum(v, 0.0)
            s = float(vv.sum())
            if s > 0.0:
                vv = vv / s
            key = tuple(np.round(vv, 12))
            if key not in seen:
                seen.add(key)
                out.append(vv)
        return out

    def _pi_two_player(self, p: Sequence[np.ndarray], strict_tol: float) -> np.ndarray:
        n1, n2 = self.n_actions
        u = self.expected_utilities(p)

        # For pi_1, player 2 may deviate against p_1.
        v2 = np.zeros(n2, dtype=float)  # player 2's payoff from each column
        w1 = np.zeros(n2, dtype=float)  # player 1's payoff at each column
        for col in range(n2):
            v2[col] = float(np.dot(p[0], self.U[1][:, col]))
            w1[col] = float(np.dot(p[0], self.U[0][:, col]))
        if float(np.max(v2)) <= float(u[1]) + strict_tol:
            pi1 = float(u[0])
        else:
            hull = build_lower_hull(list(zip(v2.tolist(), w1.tolist())))
            # The status quo p_2 is always in B_2(p), so pi_1 <= u_1(p).
            # The min clamp also protects near-indifference cases from floating
            # cancellation in the hull interpolation.
            pi1 = min(hull.min_y_ge(float(u[1])), float(u[0]))

        # For pi_2, player 1 may deviate against p_2.
        v1 = np.zeros(n1, dtype=float)  # player 1's payoff from each row
        w2 = np.zeros(n1, dtype=float)  # player 2's payoff at each row
        for row in range(n1):
            v1[row] = float(np.dot(self.U[0][row, :], p[1]))
            w2[row] = float(np.dot(self.U[1][row, :], p[1]))
        if float(np.max(v1)) <= float(u[0]) + strict_tol:
            pi2 = float(u[1])
        else:
            hull = build_lower_hull(list(zip(v1.tolist(), w2.tolist())))
            # The status quo p_1 is always in B_1(p), so pi_2 <= u_2(p).
            pi2 = min(hull.min_y_ge(float(u[0])), float(u[1]))

        return np.asarray([pi1, pi2], dtype=float)

    def performance(self, profile: Sequence[Sequence[float]], strict_tol: float = 1e-10) -> np.ndarray:
        """Exact optimin performance vector pi(profile), computed by formula."""
        p = self.validate_profile(profile)
        if self.m == 2:
            return self._pi_two_player(p, strict_tol=strict_tol)

        M_all, u_now = self.deviation_payoffs_all(p)
        pis = np.zeros(self.m, dtype=float)

        for i in range(self.m):
            opponents = [j for j in range(self.m) if j != i]
            extremes: Dict[int, List[np.ndarray]] = {
                j: self._extremes_for_deviator(
                    j, p, M_all[j], float(u_now[j]), strict_tol=strict_tol
                )
                for j in opponents
            }
            branch_order = sorted(opponents, key=lambda j: len(extremes[j]))
            table_order = list(opponents)
            table = self._i_slice(i, p, table_order)
            best = float("inf")

            def dfs(level: int, table_now: np.ndarray, order_now: List[int]) -> None:
                nonlocal best
                if level == len(branch_order):
                    val = float(np.asarray(table_now).reshape(-1)[0])
                    if val < best:
                        best = val
                    return

                # Convex averaging cannot go below the current table minimum.
                current_min = float(np.min(table_now))
                if current_min >= best - 1e-14:
                    return

                j = branch_order[level]
                for qj in extremes[j]:
                    next_table, next_order = self._contract_axis(table_now, order_now, j, qj)
                    dfs(level + 1, next_table, next_order)

            dfs(0, table, table_order)
            # Status quo opponents are included in the product set, hence
            # pi_i(p) can never exceed u_i(p).  Clamp tiny numerical overshoots.
            pis[i] = min(best, float(u_now[i])) if math.isfinite(best) else float(u_now[i])

        return pis

    def scalarized_performance(
        self,
        profile: Sequence[Sequence[float]],
        weights: Sequence[float],
        strict_tol: float = 1e-10,
    ) -> float:
        return float(np.dot(np.asarray(weights, dtype=float), self.performance(profile, strict_tol=strict_tol)))

    def performance_batch(
        self,
        profiles_by_player: Sequence[Sequence[Sequence[float]]],
        strict_tol: float = 1e-10,
    ) -> np.ndarray:
        """
        Exact optimin performance for a batch represented by player arrays.

        The two-player case is vectorized in the same way as the dedicated
        two-player numerical solver. For m >= 3, the exact extreme-product search
        remains inherently branchy, so this method loops over profiles while
        reusing cached moved payoff tensors.
        """
        P = self.validate_profile_batch(profiles_by_player)
        N = int(P[0].shape[0])
        if self.m == 2:
            u = self.expected_utilities_batch(P)
            n1, n2 = self.n_actions
            pi = np.array(u, copy=True, dtype=float)

            # pi_1: player 2 deviates against player 1's mixed strategy.
            v2 = P[0] @ self.U[1]
            w1 = P[0] @ self.U[0]
            active1 = np.max(v2, axis=1) > u[:, 1] + strict_tol
            for n in np.nonzero(active1)[0]:
                hull = build_lower_hull(list(zip(v2[n].tolist(), w1[n].tolist())))
                pi[n, 0] = min(hull.min_y_ge(float(u[n, 1])), float(u[n, 0]))

            # pi_2: player 1 deviates against player 2's mixed strategy.
            v1 = P[1] @ self.U[0].T
            w2 = P[1] @ self.U[1].T
            active2 = np.max(v1, axis=1) > u[:, 0] + strict_tol
            for n in np.nonzero(active2)[0]:
                hull = build_lower_hull(list(zip(v1[n].tolist(), w2[n].tolist())))
                pi[n, 1] = min(hull.min_y_ge(float(u[n, 0])), float(u[n, 1]))
            return pi

        out = np.zeros((N, self.m), dtype=float)
        for n in range(N):
            out[n, :] = self.performance([P[i][n] for i in range(self.m)], strict_tol=strict_tol)
        return out


# ---------------------------------------------------------------------------
# Optimization and verification
# ---------------------------------------------------------------------------


@dataclass
class OptiminResult:
    profile: List[np.ndarray]
    expected_payoffs: np.ndarray
    performance: np.ndarray
    weights: np.ndarray
    scalar_value: float
    game_shape: List[int]
    method: str
    optimizer_success: bool
    optimizer_message: str
    evaluations: int
    verification: Dict[str, Any] = field(default_factory=dict)

    def to_jsonable(self) -> Dict[str, Any]:
        return {
            "profile": [p.tolist() for p in self.profile],
            "expected_payoffs": self.expected_payoffs.tolist(),
            "performance": self.performance.tolist(),
            "weights": self.weights.tolist(),
            "scalar_value": self.scalar_value,
            "game_shape": self.game_shape,
            "method": self.method,
            "optimizer_success": self.optimizer_success,
            "optimizer_message": self.optimizer_message,
            "evaluations": self.evaluations,
            "verification": self.verification,
        }


def _normalize_weights(weights: Optional[Sequence[float]], m: int) -> np.ndarray:
    if weights is None:
        w = np.ones(m, dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
        if w.ndim != 1 or w.size != m:
            raise ValueError(f"weights must have length {m}.")
    if np.any(w <= 0.0):
        raise ValueError("All scalarization weights must be strictly positive.")
    return w / float(np.sum(w))


def _all_pure_profiles(n_actions: Sequence[int], cap: int) -> Iterable[List[np.ndarray]]:
    total = int(np.prod(np.asarray(n_actions, dtype=int)))
    if total > cap:
        return []
    return (
        pure_profile_to_mixed(actions, n_actions)
        for actions in itertools.product(*[range(n) for n in n_actions])
    )


def _random_profile(n_actions: Sequence[int], rng: np.random.Generator) -> List[np.ndarray]:
    return [rng.dirichlet(np.ones(n, dtype=float)) for n in n_actions]



def _support_stick_to_simplex(x: Sequence[float], size: int) -> np.ndarray:
    """Stick-breaking vector to a simplex of a given support size."""
    if size <= 1:
        return np.ones(1, dtype=float)
    probs = np.zeros(size, dtype=float)
    remaining = 1.0
    x_arr = np.asarray(x, dtype=float)
    for k in range(size - 1):
        y = float(np.clip(x_arr[k], 0.0, 1.0))
        probs[k] = remaining * y
        remaining -= probs[k]
    probs[-1] = max(0.0, remaining)
    s = float(probs.sum())
    return probs / s if s > 0.0 else np.r_[np.zeros(size - 1), 1.0]


def _uniform_support_x(supports: Sequence[Sequence[int]]) -> np.ndarray:
    xs: List[float] = []
    for supp in supports:
        r = len(supp)
        # Inverse stick-breaking for the uniform distribution on r actions.
        remaining = 1.0
        for _ in range(r - 1):
            prob = 1.0 / r
            xs.append(float(np.clip(prob / remaining, 0.0, 1.0)))
            remaining -= prob
    return np.asarray(xs, dtype=float)


def _support_profile_from_x(game: GameN, supports: Sequence[Sequence[int]], x: Sequence[float]) -> List[np.ndarray]:
    profile: List[np.ndarray] = []
    pos = 0
    for i, supp_raw in enumerate(supports):
        supp = list(supp_raw)
        r = len(supp)
        probs_support = _support_stick_to_simplex(np.asarray(x)[pos : pos + max(0, r - 1)], r)
        pos += max(0, r - 1)
        probs = np.zeros(game.n_actions[i], dtype=float)
        for local, action in enumerate(supp):
            probs[int(action)] = probs_support[local]
        profile.append(probs)
    return profile


def find_nash_seed_profiles(
    game: GameN,
    *,
    seed: Optional[int] = None,
    support_combo_cap: int = 5000,
    starts_per_support: int = 4,
    max_support_size: Optional[int] = None,
    residual_tol: float = 1e-8,
    inequality_tol: float = 1e-7,
    min_support_prob: float = 1e-8,
) -> List[List[np.ndarray]]:
    """
    Numerically enumerate small-support Nash equilibria for n-player games.

    This is used only as a seed generator for the optimin search.  For n > 2 the
    support equations are polynomial and this routine is intentionally capped;
    it is not advertised as a complete Nash-equilibrium enumerator for large
    games.
    """
    rng = np.random.default_rng(seed)
    support_choices: List[List[Tuple[int, ...]]] = []
    for n in game.n_actions:
        max_r = int(n) if max_support_size is None else min(int(n), int(max_support_size))
        choices: List[Tuple[int, ...]] = []
        for r in range(1, max_r + 1):
            choices.extend(tuple(c) for c in itertools.combinations(range(int(n)), r))
        support_choices.append(choices)

    out: List[List[np.ndarray]] = []
    seen = set()
    checked = 0

    for supports_tuple in itertools.product(*support_choices):
        if checked >= support_combo_cap:
            break
        checked += 1
        supports = [tuple(s) for s in supports_tuple]
        D = sum(len(s) - 1 for s in supports)

        def accept(profile: List[np.ndarray]) -> bool:
            M_all, _ = game.deviation_payoffs_all(profile)
            for i, supp in enumerate(supports):
                supp = tuple(supp)
                if any(profile[i][a] < min_support_prob for a in supp):
                    return False
                base = float(M_all[i][supp[0]])
                # Support actions must be payoff-equal.
                for a in supp[1:]:
                    if abs(float(M_all[i][a]) - base) > residual_tol * 10:
                        return False
                # Outside support actions must not be strictly better.
                for a in range(game.n_actions[i]):
                    if a not in supp and float(M_all[i][a]) > base + inequality_tol:
                        return False
            key = tuple(tuple(np.round(p, 10)) for p in profile)
            if key in seen:
                return False
            seen.add(key)
            return True

        # Pure-support case: no equations, only inequalities.
        if D == 0:
            profile = _support_profile_from_x(game, supports, [])
            if accept(profile):
                out.append(profile)
            continue

        def equations(x: np.ndarray) -> np.ndarray:
            profile = _support_profile_from_x(game, supports, x)
            M_all, _ = game.deviation_payoffs_all(profile)
            eqs: List[float] = []
            for i, supp in enumerate(supports):
                base = float(M_all[i][supp[0]])
                for a in supp[1:]:
                    eqs.append(float(M_all[i][a]) - base)
            return np.asarray(eqs, dtype=float)

        starts = [_uniform_support_x(supports)]
        for _ in range(max(0, starts_per_support - 1)):
            starts.append(rng.random(D))

        for x0 in starts:
            try:
                res = minimize(
                    lambda y: float(np.sum(equations(np.asarray(y, dtype=float)) ** 2)),
                    np.asarray(x0, dtype=float),
                    method="Powell",
                    bounds=[(0.0, 1.0)] * D,
                    options={"maxiter": 1000, "xtol": 1e-11, "ftol": 1e-11, "disp": False},
                )
            except Exception:
                continue
            residual = equations(np.asarray(res.x, dtype=float))
            if residual.size and float(np.max(np.abs(residual))) > residual_tol:
                continue
            profile = _support_profile_from_x(game, supports, res.x)
            if accept(profile):
                out.append(profile)

    return out

def _make_seed_vectors(
    game: GameN,
    *,
    rng: np.random.Generator,
    pure_seed_cap: int,
    random_starts: int,
    user_seed_profiles: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    nash_seeds: bool = True,
    nash_seed_cap: int = 5000,
    nash_seed_starts: int = 4,
    max_nash_support_size: Optional[int] = None,
    seed: Optional[int] = None,
) -> List[np.ndarray]:
    seeds: List[np.ndarray] = []
    n_actions = game.n_actions

    # Uniform profile.
    uniform = [np.ones(n, dtype=float) / n for n in n_actions]
    seeds.append(profile_to_vector(uniform))

    # Pure profiles when not too many.
    for p in _all_pure_profiles(n_actions, pure_seed_cap):
        seeds.append(profile_to_vector(p))

    # User-supplied seeds.
    if user_seed_profiles:
        for p_raw in user_seed_profiles:
            p = game.validate_profile(p_raw)
            seeds.append(profile_to_vector(p))

    # Small-support Nash-equilibrium seeds.  These are important because pi can
    # jump upward at exact no-profitable-deviation profiles; continuous optimizers
    # may approach such manifolds without landing exactly on them.
    if nash_seeds and nash_seed_cap > 0:
        for p_ne in find_nash_seed_profiles(
            game,
            seed=seed,
            support_combo_cap=nash_seed_cap,
            starts_per_support=nash_seed_starts,
            max_support_size=max_nash_support_size,
        ):
            seeds.append(profile_to_vector(p_ne))

    # Random Dirichlet profiles, drawn player-by-player in batches to reduce
    # Pyodide/Python overhead when many seed candidates are requested.
    random_starts = max(0, int(random_starts))
    if random_starts:
        draws = [rng.dirichlet(np.ones(n, dtype=float), size=random_starts) for n in n_actions]
        for r in range(random_starts):
            seeds.append(profile_to_vector([draws[i][r] for i in range(game.m)]))

    # Deduplicate.
    out: List[np.ndarray] = []
    seen = set()
    for x in seeds:
        key = tuple(np.round(x, 12))
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


def verify_pareto_undominated(
    game: GameN,
    target_pi: Sequence[float],
    *,
    target_x: Optional[np.ndarray] = None,
    strict_tol: float = 1e-10,
    pareto_tol: float = 1e-8,
    seed: Optional[int] = None,
    maxiter: int = 80,
    popsize: int = 10,
    local_maxiter: int = 250,
    extra_starts: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    Try to falsify Pareto optimality by solving, for each coordinate k,

        maximize pi_k(x) - target_pi_k
        subject to pi_j(x) >= target_pi_j for every j.

    This is a numerical dominance search.  It uses the exact performance oracle
    and the exact Pareto dominance relation, but the global search is numerical.
    """
    target = np.asarray(target_pi, dtype=float)
    D = simplex_variable_count(game.n_actions)
    if D == 0:
        return {"status": "verified_single_profile_game", "dominated": False, "witness": None}

    bounds = [(0.0, 1.0)] * D
    scale = max(1.0, abs(game.payoff_max - game.payoff_min))
    rng = np.random.default_rng(seed)
    starts: List[np.ndarray] = []
    if target_x is not None:
        starts.append(np.asarray(target_x, dtype=float))
    if extra_starts:
        starts.extend(np.asarray(x, dtype=float) for x in extra_starts)
    for _ in range(4):
        starts.append(profile_to_vector(_random_profile(game.n_actions, rng)))

    checked: List[Dict[str, Any]] = []

    for k in range(game.m):
        evals = 0

        def penalized_objective(x: np.ndarray) -> float:
            nonlocal evals
            evals += 1
            p = vector_to_profile(x, game.n_actions)
            pi = game.performance(p, strict_tol=strict_tol)
            diffs = pi - target
            # Constraint violation: target_j - pi_j > 0.
            viol = np.maximum(0.0, target - pi - pareto_tol)
            # Large normalized penalty; still lets the global search approach the boundary.
            penalty = 1.0e5 * float(np.sum((viol / scale) ** 2))
            return float(-(diffs[k] / scale) + penalty)

        candidates_x: List[np.ndarray] = []
        try:
            de = differential_evolution(
                penalized_objective,
                bounds=bounds,
                maxiter=maxiter,
                popsize=popsize,
                tol=1e-7,
                polish=False,
                init="sobol",
                seed=None if seed is None else seed + 7919 * (k + 1),
                updating="immediate",
                workers=1,
            )
            candidates_x.append(np.asarray(de.x, dtype=float))
        except Exception as exc:  # pragma: no cover - defensive for unusual SciPy failures
            checked.append({"coordinate": k, "error": repr(exc), "evaluations": evals})

        # Polish the differential-evolution candidate and a few relevant starts.
        for x0 in candidates_x + starts:
            try:
                loc = minimize(
                    penalized_objective,
                    np.asarray(x0, dtype=float),
                    method="Powell",
                    bounds=bounds,
                    options={"maxiter": local_maxiter, "xtol": 1e-9, "ftol": 1e-9, "disp": False},
                )
                candidates_x.append(np.asarray(loc.x, dtype=float))
            except Exception:
                pass

        best_record: Optional[Dict[str, Any]] = None
        for x in candidates_x:
            p = vector_to_profile(x, game.n_actions)
            pi = game.performance(p, strict_tol=strict_tol)
            diffs = pi - target
            record = {
                "coordinate": int(k),
                "gain": float(diffs[k]),
                "min_slack": float(np.min(diffs)),
                "performance": pi.tolist(),
                "profile": [pp.tolist() for pp in p],
            }
            if best_record is None or record["gain"] > best_record["gain"]:
                best_record = record
            if np.all(diffs >= -pareto_tol) and diffs[k] > pareto_tol:
                return {
                    "status": "dominated_witness_found",
                    "dominated": True,
                    "witness": record,
                    "checked": checked,
                }

        if best_record is not None:
            best_record["evaluations"] = int(evals)
            checked.append(best_record)

    return {
        "status": "no_dominating_profile_found_by_search",
        "dominated": False,
        "witness": None,
        "checked": checked,
        "note": (
            "The Pareto test used the exact pi oracle and exact dominance inequalities, "
            "but the search over mixed profiles is numerical."
        ),
    }


def find_true_optimin(
    payoffs: Sequence[ArrayLike],
    *,
    weights: Optional[Sequence[float]] = None,
    seed: Optional[int] = 0,
    method: str = "de_powell",
    de_maxiter: int = 300,
    de_popsize: int = 15,
    de_tol: float = 1e-7,
    local_maxiter: int = 600,
    local_restarts: int = 8,
    random_starts: int = 16,
    pure_seed_cap: int = 20000,
    nash_seeds: bool = True,
    nash_seed_cap: int = 5000,
    nash_seed_starts: int = 4,
    max_nash_support_size: Optional[int] = None,
    strict_tol: float = 1e-10,
    pareto_verify: bool = True,
    pareto_tol: float = 1e-8,
    dominance_maxiter: int = 80,
    dominance_popsize: int = 10,
    seed_profiles: Optional[Sequence[Sequence[Sequence[float]]]] = None,
) -> OptiminResult:
    """
    Find one optimin candidate by maximizing a positive weighted sum of pi.

    If the scalarized global maximum is solved globally, the returned profile is
    a true optimin point.  The implementation uses SciPy differential evolution
    plus Powell polishing, exact pi evaluations, pure/uniform/random seeds, and
    an optional dominance-search verification.
    """
    game = payoffs if isinstance(payoffs, GameN) else GameN.from_payoffs(payoffs)
    w = _normalize_weights(weights, game.m)
    D = simplex_variable_count(game.n_actions)
    rng = np.random.default_rng(seed)
    evals = 0

    def objective(x: np.ndarray) -> float:
        nonlocal evals
        evals += 1
        p = vector_to_profile(x, game.n_actions)
        pi = game.performance(p, strict_tol=strict_tol)
        return -float(np.dot(w, pi))

    # Degenerate case: each player has exactly one action.
    if D == 0:
        p0 = [np.ones(1, dtype=float) for _ in game.n_actions]
        u0 = game.expected_utilities(p0)
        pi0 = game.performance(p0, strict_tol=strict_tol)
        return OptiminResult(
            profile=p0,
            expected_payoffs=u0,
            performance=pi0,
            weights=w,
            scalar_value=float(np.dot(w, pi0)),
            game_shape=game.n_actions,
            method="single-profile",
            optimizer_success=True,
            optimizer_message="Only one mixed profile exists.",
            evaluations=1,
            verification={"status": "verified_single_profile_game", "dominated": False},
        )

    bounds = [(0.0, 1.0)] * D
    seeds = _make_seed_vectors(
        game,
        rng=rng,
        pure_seed_cap=pure_seed_cap,
        random_starts=random_starts,
        user_seed_profiles=seed_profiles,
        nash_seeds=nash_seeds,
        nash_seed_cap=nash_seed_cap,
        nash_seed_starts=nash_seed_starts,
        max_nash_support_size=max_nash_support_size,
        seed=seed,
    )

    # Evaluate seeds first.  This is especially important for pure/Nash-like
    # boundary solutions, which global continuous optimizers can otherwise miss.
    best_x: Optional[np.ndarray] = None
    best_obj = float("inf")
    if seeds:
        seed_profiles_batch = vectors_to_profile_batch(seeds, game.n_actions)
        seed_pi = game.performance_batch(seed_profiles_batch, strict_tol=strict_tol)
        seed_obj = -seed_pi @ w
        evals += len(seeds)
        best_seed_idx = int(np.argmin(seed_obj))
        best_obj = float(seed_obj[best_seed_idx])
        best_x = np.asarray(seeds[best_seed_idx], dtype=float)

    optimizer_success = True
    optimizer_message_parts: List[str] = []

    if method not in {"de_powell", "powell_only"}:
        raise ValueError("method must be 'de_powell' or 'powell_only'.")

    if method == "de_powell":
        try:
            de = differential_evolution(
                objective,
                bounds=bounds,
                maxiter=de_maxiter,
                popsize=de_popsize,
                tol=de_tol,
                polish=False,
                init="sobol",
                seed=seed,
                updating="immediate",
                workers=1,
            )
            optimizer_success = bool(de.success) or bool(np.isfinite(de.fun))
            optimizer_message_parts.append(f"DE: {de.message}")
            if float(de.fun) < best_obj:
                best_obj = float(de.fun)
                best_x = np.asarray(de.x, dtype=float)
            seeds.insert(0, np.asarray(de.x, dtype=float))
        except Exception as exc:  # pragma: no cover - defensive for unusual SciPy failures
            optimizer_success = False
            optimizer_message_parts.append(f"DE failed: {exc!r}")

    # Powell polishing from the best point, plus several seed points.  Powell is
    # derivative-free and handles the nonsmooth min/threshold structure better
    # than gradient methods here.
    starts: List[np.ndarray] = []
    if best_x is not None:
        starts.append(best_x)
    starts.extend(seeds[: max(0, local_restarts)])

    for x0 in starts:
        try:
            loc = minimize(
                objective,
                np.asarray(x0, dtype=float),
                method="Powell",
                bounds=bounds,
                options={"maxiter": local_maxiter, "xtol": 1e-10, "ftol": 1e-10, "disp": False},
            )
            optimizer_message_parts.append(f"Powell: {loc.message}")
            if float(loc.fun) < best_obj:
                best_obj = float(loc.fun)
                best_x = np.asarray(loc.x, dtype=float)
        except Exception as exc:  # pragma: no cover
            optimizer_message_parts.append(f"Powell failed from a start: {exc!r}")

    if best_x is None:
        raise RuntimeError("No candidate profile was produced by the optimizer.")

    profile = vector_to_profile(best_x, game.n_actions)
    expected = game.expected_utilities(profile)
    pi = game.performance(profile, strict_tol=strict_tol)
    scalar = float(np.dot(w, pi))

    verification: Dict[str, Any] = {
        "positive_weight_scalarization": True,
        "scalarization_statement": (
            "A global maximizer of this strictly positive weighted sum of pi is Pareto-undominated."
        ),
        "candidate_vector": best_x.tolist(),
        "strict_tol": strict_tol,
        "pareto_tol": pareto_tol,
    }

    if pareto_verify:
        verification["dominance_search"] = verify_pareto_undominated(
            game,
            pi,
            target_x=best_x,
            strict_tol=strict_tol,
            pareto_tol=pareto_tol,
            seed=seed,
            maxiter=dominance_maxiter,
            popsize=dominance_popsize,
            local_maxiter=max(100, local_maxiter // 3),
            extra_starts=seeds[: max(0, local_restarts)],
        )

    return OptiminResult(
        profile=profile,
        expected_payoffs=expected,
        performance=pi,
        weights=w,
        scalar_value=scalar,
        game_shape=game.n_actions,
        method=method,
        optimizer_success=optimizer_success,
        optimizer_message=" | ".join(optimizer_message_parts),
        evaluations=evals,
        verification=verification,
    )


def default_weight_grid_nplayer(m: int, n: int) -> List[np.ndarray]:
    """Deterministic positive weight grid for a small n-player sweep."""
    m = int(m)
    n = max(1, int(n))
    if m <= 0:
        raise ValueError("number of players must be positive")
    if m == 1:
        return [np.ones(1, dtype=float)]
    if m == 2:
        alphas = np.linspace(0.05, 0.95, n) if n > 1 else np.array([0.5])
        return [np.asarray([1.0 - a, a], dtype=float) for a in alphas]

    weights: List[np.ndarray] = [np.ones(m, dtype=float) / m]
    if n == 1:
        return weights
    alphas = np.linspace(0.55, 0.95, max(1, n - 1))
    for r, alpha in enumerate(alphas):
        i = r % m
        w = np.full(m, (1.0 - float(alpha)) / (m - 1), dtype=float)
        w[i] = float(alpha)
        weights.append(w)
    return weights[:n]


def parse_sweep_weights_nplayer(text: Optional[str], m: int, default_n: int = 11) -> List[np.ndarray]:
    """
    Parse n-player sweep weights.

    For two players, "0.1,0.5,0.9" is treated as alpha values and converted to
    (1-alpha, alpha).  For any player count, explicit vectors may be supplied as
    colon-separated entries, e.g. "2:1:1,1:2:1,1:1:2".
    """
    if text is None or not str(text).strip():
        return default_weight_grid_nplayer(m, default_n)
    raw = str(text).strip()
    tokens = [t.strip() for t in raw.replace(";", ",").split(",") if t.strip()]
    if not tokens:
        return default_weight_grid_nplayer(m, default_n)

    weights: List[np.ndarray] = []
    if any(":" in t for t in tokens):
        for t in tokens:
            parts = [float(x) for x in t.split(":") if x.strip()]
            if len(parts) != m:
                raise ValueError(f"explicit sweep weight {t!r} must have {m} entries")
            w = _normalize_weights(parts, m)
            weights.append(w)
    else:
        if m != 2:
            raise ValueError("non-pair sweep weights for n-player games must use colon-separated vectors")
        for t in tokens:
            alpha = float(t)
            if not (0.0 < alpha < 1.0):
                raise ValueError("alpha sweep entries must lie in (0, 1)")
            weights.append(np.asarray([1.0 - alpha, alpha], dtype=float))
    return weights


def frontier_sweep(
    payoffs: Sequence[ArrayLike],
    *,
    weights_grid: Optional[Sequence[Sequence[float]]] = None,
    seed: Optional[int] = 0,
    method: str = "de_powell",
    de_maxiter: int = 300,
    de_popsize: int = 15,
    de_tol: float = 1e-7,
    local_maxiter: int = 600,
    local_restarts: int = 8,
    random_starts: int = 16,
    pure_seed_cap: int = 20000,
    nash_seeds: bool = True,
    nash_seed_cap: int = 5000,
    nash_seed_starts: int = 4,
    max_nash_support_size: Optional[int] = None,
    strict_tol: float = 1e-10,
    pareto_verify: bool = True,
    pareto_tol: float = 1e-8,
    dominance_maxiter: int = 80,
    dominance_popsize: int = 10,
    seed_profiles: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    seed_profile_source: str = "seed-profile",
) -> Dict[str, Any]:
    """Run positive-weight scalarizations over a grid and Pareto-filter results."""
    game = payoffs if isinstance(payoffs, GameN) else GameN.from_payoffs(payoffs)
    weights = [np.asarray(w, dtype=float) for w in (weights_grid or default_weight_grid_nplayer(game.m, 11))]
    base_weight = _normalize_weights(np.ones(game.m, dtype=float), game.m)
    by_weight: Dict[str, Any] = {}
    results: List[OptiminResult] = []
    warm_profiles: List[List[np.ndarray]] = []
    if seed_profiles:
        seen_seed_profiles = set()
        for p_raw in seed_profiles:
            prof = game.validate_profile(p_raw)
            key = tuple(tuple(np.round(np.asarray(p, dtype=float), 12)) for p in prof)
            if key in seen_seed_profiles:
                continue
            seen_seed_profiles.add(key)
            warm_profiles.append(prof)
            expected = game.expected_utilities(prof)
            pi = game.performance(prof, strict_tol=strict_tol)
            results.append(
                OptiminResult(
                    profile=prof,
                    expected_payoffs=expected,
                    performance=pi,
                    weights=base_weight,
                    scalar_value=float(np.dot(base_weight, pi)),
                    game_shape=game.n_actions,
                    method=str(seed_profile_source or "seed-profile"),
                    optimizer_success=True,
                    optimizer_message="Seed profile evaluated directly.",
                    evaluations=1,
                    verification={
                        "seed_profile": True,
                        "strict_tol": strict_tol,
                        "pareto_tol": pareto_tol,
                    },
                )
            )

    for idx, w_raw in enumerate(weights):
        w = _normalize_weights(w_raw, game.m)
        run_seed = None if seed is None else int(seed) + 104729 * idx
        result = find_true_optimin(
            game,
            weights=w,
            seed=run_seed,
            method=method,
            de_maxiter=de_maxiter,
            de_popsize=de_popsize,
            de_tol=de_tol,
            local_maxiter=local_maxiter,
            local_restarts=local_restarts,
            random_starts=random_starts,
            pure_seed_cap=pure_seed_cap,
            nash_seeds=nash_seeds,
            nash_seed_cap=nash_seed_cap,
            nash_seed_starts=nash_seed_starts,
            max_nash_support_size=max_nash_support_size,
            strict_tol=strict_tol,
            pareto_verify=pareto_verify,
            pareto_tol=pareto_tol,
            dominance_maxiter=dominance_maxiter,
            dominance_popsize=dominance_popsize,
            seed_profiles=warm_profiles,
        )
        key = ",".join(f"{float(x):.12g}" for x in result.weights)
        by_weight[key] = result.to_jsonable()
        results.append(result)
        warm_profiles.append(result.profile)

        # Deduplicate warm profiles and keep the list modest.
        seen = set()
        compact: List[List[np.ndarray]] = []
        for prof in warm_profiles:
            k = tuple(tuple(np.round(np.asarray(p, dtype=float), 12)) for p in prof)
            if k not in seen:
                seen.add(k)
                compact.append(prof)
        warm_profiles = compact[-64:]

    values = [r.performance for r in results]
    keep = pareto_front_indices(values, tol=pareto_tol)
    frontier = [results[i].to_jsonable() for i in keep]
    frontier.sort(key=lambda d: tuple(-float(x) for x in d["performance"]))
    best_idx = int(np.argmax([r.scalar_value for r in results])) if results else -1
    return {
        "frontier": frontier,
        "by_weight": by_weight,
        "weights_grid": [[float(x) for x in _normalize_weights(w, game.m)] for w in weights],
        "num_candidates_union": len(results),
        "num_frontier": len(frontier),
        "best": None if best_idx < 0 else results[best_idx].to_jsonable(),
        "method": f"frontier_sweep/{method}",
    }


def print_sweep_result(result: Dict[str, Any], digits: int = 10, frontier_limit: int = 20) -> None:
    print("Weight-sweep candidate Pareto frontier")
    print(f"  weights solved: {len(result.get('weights_grid', []))}")
    print(f"  union candidates: {result.get('num_candidates_union')}   frontier size: {result.get('num_frontier')}")
    frontier = result.get("frontier") or []
    for idx, item in enumerate(frontier[:frontier_limit], start=1):
        pi = item.get("performance", [])
        u = item.get("expected_payoffs", [])
        w = item.get("weights", [])
        print(
            f"  #{idx}: pi=(" + ", ".join(_fmt_float(float(x), digits) for x in pi) + ") "
            f"u=(" + ", ".join(_fmt_float(float(x), digits) for x in u) + ") "
            f"weights=(" + ", ".join(_fmt_float(float(x), digits) for x in w) + ")"
        )


# ---------------------------------------------------------------------------
# Printing and CLI
# ---------------------------------------------------------------------------


def _fmt_float(x: float, digits: int = 10) -> str:
    if abs(x) < 10 ** (-(digits - 2)):
        x = 0.0
    return f"{x:.{digits}g}"


def print_result(result: OptiminResult, labels: Optional[Sequence[Sequence[str]]] = None, digits: int = 10) -> None:
    m = len(result.profile)
    if labels is None:
        labels = [[f"a{i + 1}_{s + 1}" for s in range(len(result.profile[i]))] for i in range(m)]

    print("Optimin candidate found by positive weighted scalarization")
    print(f"Game shape: {result.game_shape}")
    print("Weights: (" + ", ".join(_fmt_float(x, digits) for x in result.weights) + ")")
    print(f"Scalarized value w·pi: {_fmt_float(result.scalar_value, digits)}")
    print(f"Expected payoff u(p): (" + ", ".join(_fmt_float(x, digits) for x in result.expected_payoffs) + ")")
    print(f"Performance pi(p): (" + ", ".join(_fmt_float(x, digits) for x in result.performance) + ")")
    print("Mixed profile:")
    for i, probs in enumerate(result.profile):
        parts = []
        for s, prob in enumerate(probs):
            if prob > 10 ** (-(digits - 2)):
                parts.append(f"{_fmt_float(float(prob), digits)}·{labels[i][s]}")
        print(f"  P{i + 1}: " + (" + ".join(parts) if parts else "0"))

    print(f"Optimizer evaluations: {result.evaluations}")
    if result.optimizer_message:
        print(f"Optimizer message: {result.optimizer_message}")

    dom = result.verification.get("dominance_search")
    if isinstance(dom, dict):
        print(f"Dominance search: {dom.get('status')}")
        if dom.get("dominated"):
            wit = dom.get("witness", {})
            print("Dominating witness performance: (" + ", ".join(_fmt_float(x, digits) for x in wit.get("performance", [])) + ")")
        else:
            print("No Pareto-dominating profile was found by the verification search.")


def _load_game_json(path: Path) -> Tuple[List[Any], Optional[List[List[str]]]]:
    data = json.loads(path.read_text())
    labels = None
    if isinstance(data, dict):
        if "payoffs" not in data:
            raise ValueError("JSON object must contain a 'payoffs' key.")
        labels = data.get("labels")
        return data["payoffs"], labels
    return data, labels


def _demo_game() -> List[Any]:
    # Chicken.
    U1 = [[0, 7], [2, 6]]
    U2 = [[0, 2], [7, 6]]
    return [U1, U2]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Find an optimin candidate in an n-player finite game.")
    parser.add_argument("--game", type=Path, default=None, help="JSON file containing [U1, ..., Um] or {'payoffs': ...}.")
    parser.add_argument("--weights", type=float, nargs="*", default=None, help="Strictly positive scalarization weights.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=["de_powell", "powell_only"], default="de_powell")
    parser.add_argument("--de-maxiter", type=int, default=300)
    parser.add_argument("--de-popsize", type=int, default=15)
    parser.add_argument("--local-maxiter", type=int, default=600)
    parser.add_argument("--local-restarts", type=int, default=8)
    parser.add_argument("--random-starts", type=int, default=16)
    parser.add_argument("--pure-seed-cap", type=int, default=20000)
    parser.add_argument("--no-nash-seeds", action="store_true", help="Do not try small-support Nash-equilibrium seeds.")
    parser.add_argument("--nash-seed-cap", type=int, default=5000)
    parser.add_argument("--nash-seed-starts", type=int, default=4)
    parser.add_argument("--max-nash-support-size", type=int, default=None)
    parser.add_argument("--strict-tol", type=float, default=1e-10)
    parser.add_argument("--pareto-tol", type=float, default=1e-8)
    parser.add_argument("--no-verify", action="store_true", help="Skip dominance-search verification.")
    parser.add_argument("--dominance-maxiter", type=int, default=80)
    parser.add_argument("--dominance-popsize", type=int, default=10)
    parser.add_argument("--frontier-sweep", type=int, default=0, help="Solve this many weight-grid points instead of one scalarization.")
    parser.add_argument("--sweep-weights", type=str, default=None, help="Comma alpha list for 2P, or colon vectors like 2:1:1,1:2:1 for n-player.")
    parser.add_argument("--frontier-limit", type=int, default=20)
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write the result as JSON.")
    args = parser.parse_args(argv)

    labels = None
    if args.game is None:
        payoffs = _demo_game()
        print("No --game supplied; running the built-in 2-player Chicken demo.\n")
    else:
        payoffs, labels = _load_game_json(args.game)

    game_for_weights = GameN.from_payoffs(payoffs)
    if int(args.frontier_sweep) > 0 or args.sweep_weights:
        weights_grid = parse_sweep_weights_nplayer(
            args.sweep_weights,
            game_for_weights.m,
            default_n=max(1, int(args.frontier_sweep) or 11),
        )
        result = frontier_sweep(
            game_for_weights,
            weights_grid=weights_grid,
            seed=args.seed,
            method=args.method,
            de_maxiter=args.de_maxiter,
            de_popsize=args.de_popsize,
            local_maxiter=args.local_maxiter,
            local_restarts=args.local_restarts,
            random_starts=args.random_starts,
            pure_seed_cap=args.pure_seed_cap,
            nash_seeds=not args.no_nash_seeds,
            nash_seed_cap=args.nash_seed_cap,
            nash_seed_starts=args.nash_seed_starts,
            max_nash_support_size=args.max_nash_support_size,
            strict_tol=args.strict_tol,
            pareto_verify=not args.no_verify,
            pareto_tol=args.pareto_tol,
            dominance_maxiter=args.dominance_maxiter,
            dominance_popsize=args.dominance_popsize,
        )
        print_sweep_result(result, frontier_limit=int(args.frontier_limit))
    else:
        result = find_true_optimin(
            game_for_weights,
            weights=args.weights,
            seed=args.seed,
            method=args.method,
            de_maxiter=args.de_maxiter,
            de_popsize=args.de_popsize,
            local_maxiter=args.local_maxiter,
            local_restarts=args.local_restarts,
            random_starts=args.random_starts,
            pure_seed_cap=args.pure_seed_cap,
            nash_seeds=not args.no_nash_seeds,
            nash_seed_cap=args.nash_seed_cap,
            nash_seed_starts=args.nash_seed_starts,
            max_nash_support_size=args.max_nash_support_size,
            strict_tol=args.strict_tol,
            pareto_verify=not args.no_verify,
            pareto_tol=args.pareto_tol,
            dominance_maxiter=args.dominance_maxiter,
            dominance_popsize=args.dominance_popsize,
        )
        print_result(result, labels=labels)

    if args.json_out is not None:
        payload = result.to_jsonable() if isinstance(result, OptiminResult) else result
        args.json_out.write_text(json.dumps(payload, indent=2))
        print(f"\nWrote JSON result to {args.json_out}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
