"""
nash_pure_nperson.py

Compute pure Nash equilibria for a finite n-player normal-form game.

Input format
------------
payoffs = [U_1, U_2, ..., U_n]

Each U_i is player i's payoff table and must have the same n-dimensional
shape, where dimension i is the strategy set of player i. 2-player SymPy
Matrix inputs are also accepted, so a pair of matrices works in the familiar
bimatrix-game style.

Profiles are printed in 1-indexed form to match mathematical/game-theory
coordinate notation. Internally, Python uses 0-indexing.
"""

from itertools import product
import time

try:
    from sympy.matrices.matrixbase import MatrixBase
except Exception:  # pragma: no cover - SymPy is optional unless matrices are used.
    MatrixBase = ()


def payoff_shape(table):
    """
    Return the shape of a payoff table.

    Supported table types:
      - NumPy arrays and SymPy N-dimensional arrays via .shape
      - SymPy Matrix for 2-player games
      - Rectangular nested Python lists/tuples
    """
    if isinstance(table, MatrixBase):
        return (table.rows, table.cols)

    if hasattr(table, "shape"):
        shape = tuple(int(x) for x in table.shape)
        if shape:
            return shape

    if isinstance(table, (list, tuple)):
        return _nested_shape(table)

    raise TypeError(f"Unsupported payoff table type: {type(table).__name__}")


def _nested_shape(table):
    """Infer and validate the rectangular shape of a nested list/tuple."""
    if not isinstance(table, (list, tuple)):
        return ()
    if len(table) == 0:
        return (0,)

    first_shape = _nested_shape(table[0])
    for subtable in table[1:]:
        if _nested_shape(subtable) != first_shape:
            raise ValueError("Nested payoff tables must be rectangular.")
    return (len(table),) + first_shape


def get_payoff(table, profile):
    """
    Get table[profile] for NumPy/SymPy arrays, SymPy matrices, or nested lists.
    profile is a tuple of 0-indexed strategy choices.
    """
    if isinstance(table, MatrixBase):
        if len(profile) != 2:
            raise ValueError("A SymPy Matrix can only represent a 2-player payoff table.")
        return table[profile[0], profile[1]]

    try:
        return table[profile]
    except Exception:
        value = table
        for index in profile:
            value = value[index]
        return value


def is_strictly_better(candidate, current):
    """
    Return True exactly when candidate > current.

    This wrapper gives a useful error for symbolic expressions whose ordering
    cannot be decided. Numeric integers, floats, Fractions, and SymPy numeric
    values work normally.
    """
    try:
        return bool(candidate > current)
    except TypeError as exc:
        raise ValueError(
            "Could not compare payoffs. Pure Nash checking requires payoffs "
            "with a decidable numeric order."
        ) from exc


def validate_game(payoffs):
    """
    Validate payoffs and return the common strategy-count shape.
    """
    if not isinstance(payoffs, (list, tuple)) or len(payoffs) == 0:
        raise ValueError("payoffs must be a non-empty list/tuple [U_1, ..., U_n].")

    n_players = len(payoffs)
    shape = payoff_shape(payoffs[0])

    if len(shape) != n_players:
        raise ValueError(
            f"Expected {n_players} payoff-table dimensions, one per player, "
            f"but the tables have shape {shape}."
        )

    if any(size <= 0 for size in shape):
        raise ValueError(f"Each player must have at least one strategy; got shape {shape}.")

    for player, table in enumerate(payoffs, start=1):
        table_shape = payoff_shape(table)
        if table_shape != shape:
            raise ValueError(
                f"All payoff tables must have the same shape. "
                f"Player 1 has {shape}, but player {player} has {table_shape}."
            )

    return shape


def pure_nash_equilibria(payoffs):
    """
    Compute all pure Nash equilibria.

    Returns a list of tuples:
        [((s_1, ..., s_n), (u_1, ..., u_n)), ...]

    The returned strategy profiles are 1-indexed for display convenience.
    """
    shape = validate_game(payoffs)
    n_players = len(payoffs)

    equilibria = []
    all_profiles = product(*(range(strategy_count) for strategy_count in shape))

    for profile in all_profiles:
        is_equilibrium = True

        for player in range(n_players):
            current_payoff = get_payoff(payoffs[player], profile)

            for alternative_strategy in range(shape[player]):
                if alternative_strategy == profile[player]:
                    continue

                deviated_profile = list(profile)
                deviated_profile[player] = alternative_strategy
                deviated_profile = tuple(deviated_profile)

                deviation_payoff = get_payoff(payoffs[player], deviated_profile)
                if is_strictly_better(deviation_payoff, current_payoff):
                    is_equilibrium = False
                    break

            if not is_equilibrium:
                break

        if is_equilibrium:
            one_indexed_profile = tuple(strategy + 1 for strategy in profile)
            payoff_vector = tuple(get_payoff(payoffs[player], profile) for player in range(n_players))
            equilibria.append((one_indexed_profile, payoff_vector))

    return equilibria


def print_pure_nash_equilibria(payoffs):
    """Print pure Nash equilibria in a compact text format."""
    equilibria = pure_nash_equilibria(payoffs)

    print("Pure Nash equilibria:")
    if not equilibria:
        print("No pure Nash equilibria found.")
        return equilibria

    for profile, payoff_vector in equilibria:
        profile_text = ", ".join(f"s{i + 1}={strategy}" for i, strategy in enumerate(profile))
        print(f"Pure Nash equilibrium: ({profile_text}), original payoff = {payoff_vector}")

    return equilibria


if __name__ == "__main__":
    start_time = time.time()

    # ------------------------------------------------------------------
    # Example 1: 2-player Prisoner's Dilemma using SymPy matrices.
    # Strategies: 1 = Cooperate, 2 = Defect.
    # Expected pure Nash equilibrium: (s1=2, s2=2), payoff = (1, 1).
    # ------------------------------------------------------------------
    try:
        from sympy import Matrix

        U_1 = Matrix([[3, 0],
                      [5, 1]])
        U_2 = Matrix([[3, 5],
                      [0, 1]])

        PAYOFFS = [U_1, U_2]
        print("Example 1: Prisoner's Dilemma")
        print_pure_nash_equilibria(PAYOFFS)
        print()
    except ImportError:
        print("SymPy is not installed; skipping the matrix example.")
        print()

    # ------------------------------------------------------------------
    # Example 2: 3-player coordination game using nested Python lists.
    # Each player chooses strategy 1 or 2. Everyone receives payoff 1 if
    # all choose the same strategy, and payoff 0 otherwise.
    # Expected pure Nash equilibria: (1,1,1) and (2,2,2).
    # ------------------------------------------------------------------
    def coordination_payoff(profile):
        return 1 if len(set(profile)) == 1 else 0

    U = [[[coordination_payoff((i, j, k)) for k in range(2)]
          for j in range(2)]
         for i in range(2)]

    PAYOFFS_3P = [U, U, U]
    print("Example 2: 3-player coordination game")
    print_pure_nash_equilibria(PAYOFFS_3P)

    print("Done. Computation took %.6f seconds" % (time.time() - start_time))
