# Browser-friendly shim around the algorithmic core of
# Scripts/2x2x2_Games_Equilibria-main/ (Sahar Jahani; Jahani & von Stengel,
# "Automated equilibrium analysis of 2x2x2 games", SAGT 2022).
#
# The original codebase imports matplotlib at module load to support
# visualization. The browser solver only needs equilibrium components, so this
# file registers stub matplotlib modules in sys.modules before the academic
# code is imported, then exposes a thin solve_2x2x2(payoff) entry point.

import sys
import types
from fractions import Fraction
from math import lcm


# ---------- stub matplotlib so the academic modules import cleanly ----------
def _install_mpl_stubs():
    if "matplotlib" in sys.modules:
        return
    mpl = types.ModuleType("matplotlib")
    mpl.use = lambda *a, **kw: None  # noqa: E731
    sys.modules["matplotlib"] = mpl

    pyplot = types.ModuleType("matplotlib.pyplot")
    for name in ("figure", "subplots", "show", "savefig", "close", "plot",
                 "scatter", "title", "xlabel", "ylabel", "axis", "legend",
                 "grid", "tight_layout", "xlim", "ylim", "gca", "gcf",
                 "subplots_adjust", "text", "fill", "fill_between"):
        setattr(pyplot, name, lambda *a, **kw: None)
    sys.modules["matplotlib.pyplot"] = pyplot
    mpl.pyplot = pyplot

    animation = types.ModuleType("matplotlib.animation")
    class _DummyAnim:  # noqa: D401
        def __init__(self, *a, **kw): pass
        def save(self, *a, **kw): return None
    animation.FuncAnimation = _DummyAnim
    sys.modules["matplotlib.animation"] = animation
    mpl.animation = animation

    mpl_toolkits = types.ModuleType("mpl_toolkits")
    mplot3d = types.ModuleType("mpl_toolkits.mplot3d")
    sys.modules["mpl_toolkits"] = mpl_toolkits
    sys.modules["mpl_toolkits.mplot3d"] = mplot3d


# ---------- load the academic source as proper sys.modules entries ----------
def _load_partialalg():
    """Load PartialAlg + its dependencies from the original folder.

    The folder is shipped at runtime alongside this script. We exec the .py
    files into module namespaces so PartialAlg can `import modules as md` and
    `import hyperbola_equal_distance as hed` as it does on disk.
    """
    if "PartialAlg" in sys.modules and "modules" in sys.modules:
        _ensure_modules_initialized()
        return sys.modules["PartialAlg"]

    _install_mpl_stubs()

    # Look up the bundled source folder. In Pyodide we mount the JS-fetched
    # source into sys.modules under the bare names expected by the original
    # files. The host (app.js) fetches these files and injects their source
    # into _2x2x2_SRC before invoking solve_2x2x2.
    host_module = sys.modules.get(__name__)
    src = globals().get("_2x2x2_SRC")
    if host_module is not None:
        src = host_module.__dict__.get("_2x2x2_SRC", src)
    if src is None:
        raise RuntimeError(
            "nash_solver_2x2x2 requires the host to inject _2x2x2_SRC with keys "
            "'modules', 'hyperbola_equal_distance', 'PartialAlg' before use."
        )

    for name in ("hyperbola_equal_distance", "modules", "PartialAlg"):
        if name not in src:
            raise RuntimeError(f"_2x2x2_SRC missing {name!r}")
        m = types.ModuleType(name)
        m.__name__ = name
        m.__file__ = name + ".py"
        sys.modules[name] = m
        exec(compile(src[name], name + ".py", "exec"), m.__dict__)

    _ensure_modules_initialized()

    # PartialAlg's `from PartialAlg import PartialAlg` style isn't used inside
    # the file, but `import modules as md` is -- both are satisfied above.
    return sys.modules["PartialAlg"]


def _ensure_modules_initialized():
    md = sys.modules.get("modules")
    if md is None:
        return
    if not hasattr(md, "PERCISION") or not hasattr(md, "PERCISION_DECIMAL"):
        md.initialize()


# ---------- exact fallback checks for point equilibria ----------
def _normalized_diff(payoff, player, point):
    """Expected payoff(action 1) - payoff(action 0) for one player.

    `payoff` is the normalized 3x4 matrix used by PartialAlg. A point is
    [p, q, r], where each coordinate is the probability of that player using
    action 1. Player i's normalized row is indexed by the other two players:
    var1=(i+1)%3 and var2=(i-1)%3.
    """
    row = [_to_frac(v) for v in payoff[player]]
    var1 = (player + 1) % 3
    var2 = (player - 1) % 3
    y = point[var1]
    z = point[var2]
    return (
        row[0] * (1 - y) * (1 - z)
        + row[1] * y * (1 - z)
        + row[2] * (1 - y) * z
        + row[3] * y * z
    )


def _is_equilibrium_point(payoff, point):
    """Exact Nash check for a single 2x2x2 mixed-strategy point."""
    point = [_to_frac(v) for v in point]
    if any(v < 0 or v > 1 for v in point):
        return False
    for player, own_prob in enumerate(point):
        diff = _normalized_diff(payoff, player, point)
        if own_prob == 0:
            if diff > 0:
                return False
        elif own_prob == 1:
            if diff < 0:
                return False
        elif diff != 0:
            return False
    return True


def _point_key(point):
    return tuple((v.numerator, v.denominator) for v in point)


def _sympy_rational_to_fraction(value):
    """Return Fraction for exact rational SymPy values; otherwise None."""
    try:
        import sympy as sp
        value = sp.simplify(value)
        if value.free_symbols:
            return None
        if value.is_Rational:
            return Fraction(int(value.p), int(value.q))
        # Some linear solves produce Float(0.5). Keep only a close candidate;
        # exact validation by _is_equilibrium_point is applied afterwards.
        if value.is_number and value.is_real:
            return Fraction(float(value)).limit_denominator(10 ** 4)
    except Exception:
        return None
    return None


def _fallback_point_equilibria(payoff):
    """Enumerate exact point equilibria missed by degenerate upstream cases.

    The bundled Jahani/von Stengel implementation is strong on geometric
    partial-equilibrium components, but some linear/degenerate systems can be
    skipped. This support-pattern fallback solves only fully determined point
    equilibria, then validates every candidate by exact Nash inequalities.
    """
    payoff = [[_to_frac(v) for v in row] for row in payoff]
    out = []
    seen = set()

    def add(point):
        point = [_to_frac(v) for v in point]
        if not _is_equilibrium_point(payoff, point):
            return
        key = _point_key(point)
        if key not in seen:
            seen.add(key)
            out.append(point)

    # Pure points do not need SymPy.
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                add([Fraction(a), Fraction(b), Fraction(c)])

    # Mixed support patterns: 0 = pure action 0, 1 = pure action 1, 2 = mixed.
    try:
        import sympy as sp
    except Exception:
        return out

    symbols = sp.symbols("p q r")

    def sp_frac(v):
        v = _to_frac(v)
        return sp.Rational(v.numerator, v.denominator)

    def diff_expr(player, coords):
        row = [sp_frac(v) for v in payoff[player]]
        var1 = (player + 1) % 3
        var2 = (player - 1) % 3
        y = coords[var1]
        z = coords[var2]
        return sp.expand(
            row[0] * (1 - y) * (1 - z)
            + row[1] * y * (1 - z)
            + row[2] * (1 - y) * z
            + row[3] * y * z
        )

    for states in (
        (s0, s1, s2)
        for s0 in (0, 1, 2)
        for s1 in (0, 1, 2)
        for s2 in (0, 1, 2)
    ):
        if 2 not in states:
            continue
        coords = []
        vars_to_solve = []
        for i, state in enumerate(states):
            if state == 2:
                coords.append(symbols[i])
                vars_to_solve.append(symbols[i])
            else:
                coords.append(sp.Integer(state))
        equations = [diff_expr(i, coords) for i, state in enumerate(states) if state == 2]
        try:
            solutions = sp.solve(equations, vars_to_solve, dict=True)
        except Exception:
            continue
        if isinstance(solutions, dict):
            solutions = [solutions]
        for sol in solutions:
            point = []
            fully_determined = True
            for i, state in enumerate(states):
                if state == 0:
                    point.append(Fraction(0))
                elif state == 1:
                    point.append(Fraction(1))
                else:
                    if symbols[i] not in sol:
                        fully_determined = False
                        break
                    val = _sympy_rational_to_fraction(sol[symbols[i]])
                    if val is None or not (0 < val < 1):
                        fully_determined = False
                        break
                    point.append(val)
            if fully_determined:
                add(point)
    return out


# ---------- public entry point ----------
def _to_frac(v):
    if isinstance(v, Fraction):
        return v
    if isinstance(v, str):
        return Fraction(v)
    return Fraction(v)


def solve_2x2x2(payoff):
    """payoff: 3 x 4 nested list with entries convertible to Fraction.

    Row p (= 0,1,2) is player p+1's payoffs in the order (A,B,C,D) =
    ((0,0),(1,0),(0,1),(1,1)) over the *other two* players' joint actions
    (the convention used by PartialAlg.compute_coefficients).

    Returns a dict:
      {
        "pure_partial":  list[ list[ [p,q,r] ] ],   # each inner list is one
                                                     # connected component
                                                     # (1 point or 2 endpoints
                                                     # of a segment)
        "completely_mixed": list[ [p,q,r] ],
      }
    where p, q, r are Fractions in [0,1].
    """
    pa_mod = _load_partialalg()
    PartialAlg = pa_mod.PartialAlg

    # Build a row-wise integer-scaled payoff matrix. Multiplying one player's
    # payoff row by a positive constant preserves that player's best-response
    # equation, and avoids Fraction(float, float) failures inside the original
    # helper code.
    if len(payoff) != 3 or any(len(r) != 4 for r in payoff):
        raise ValueError("payoff must be 3 rows x 4 cols")

    import numpy as np
    frac_payoff = [[_to_frac(v) for v in row] for row in payoff]
    scaled_payoff = []
    for row in frac_payoff:
        denom = 1
        for v in row:
            denom = lcm(denom, v.denominator)
        scaled_payoff.append([int(v * denom) for v in row])
    np_payoff = np.array(scaled_payoff, dtype=object)

    pa = PartialAlg(payoff=np_payoff)
    pa.compute_coefficients()
    pa.compute_partial_equilibria()
    pa.compute_mixed_equilibria_algebraic()

    def _coerce_point(pt):
        # Each coordinate is either a Python int (0/1 for fixed players), an
        # NFraction from the academic helper module, or a rounded numeric root.
        # Convert everything to Fraction.
        out = []
        for v in pt:
            if isinstance(v, Fraction):
                out.append(v)
            elif isinstance(v, int):
                out.append(Fraction(v))
            else:
                f = float(v)
                # The upstream algebraic branch rounds numeric roots to six
                # decimals. Reconstruct simple rationals such as 0.285714 -> 2/7
                # rather than exact decimal fractions like 142857/500000.
                out.append(Fraction(f).limit_denominator(10 ** 4))
        return out

    pure_partial = []
    existing_partial_points = set()
    for component in pa._partial_eq:
        # component is a list of 1 or 2 points
        coerced_component = [_coerce_point(pt) for pt in component]
        pure_partial.append(coerced_component)
        for pt in coerced_component:
            existing_partial_points.add(_point_key(pt))

    # The upstream code stores mixed equilibria using the same component
    # container as partial equilibria. Flatten that one level, but classify the
    # resulting point by support: points with boundary coordinates are partial
    # components, not completely mixed equilibria.
    completely_mixed = []
    existing_mixed_points = set()

    def add_point_from_mixed_bucket(pt):
        pt = _coerce_point(pt)
        key = _point_key(pt)
        if all(0 < c < 1 for c in pt):
            if key not in existing_mixed_points:
                completely_mixed.append(pt)
                existing_mixed_points.add(key)
        elif key not in existing_partial_points:
            pure_partial.append([pt])
            existing_partial_points.add(key)

    for item in pa._mixed_eq:
        if (
            isinstance(item, (list, tuple))
            and item
            and isinstance(item[0], (list, tuple))
        ):
            for pt in item:
                add_point_from_mixed_bucket(pt)
        else:
            add_point_from_mixed_bucket(item)

    # Add exact point equilibria found by the support-pattern fallback. This
    # covers linear degenerate completely mixed cases while preserving the
    # upstream component output.
    existing_points = set(existing_partial_points) | set(existing_mixed_points)

    for pt in _fallback_point_equilibria(frac_payoff):
        key = _point_key(pt)
        if key in existing_points:
            continue
        if all(0 < c < 1 for c in pt):
            completely_mixed.append(pt)
            existing_mixed_points.add(key)
        else:
            pure_partial.append([pt])
            existing_partial_points.add(key)
        existing_points.add(key)

    return {
        "pure_partial": pure_partial,
        "completely_mixed": completely_mixed,
    }
