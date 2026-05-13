"""
Pure-strategy Optimin solver for finite two-player and n-player games.

For two-player games, the public functions compute each pure profile's
performance vector and return the Pareto-undominated profiles. For n-player
games, payoff vectors are provided in flat row-major profile order.
"""

from sympy import Matrix, Min, sign
import time

def performance_function(u_1, u_2):
    """
    For each cell (x,y), compute the performance payoffs for P1 and P2.
    
    Returns two flattened lists, pi_1 and pi_2.
    """
    row = u_1.rows
    col = u_1.cols

    pi_1 = []
    for x in range(row):
        for y in range(col):
            val = u_1[x, y]
            # For P1: check if P2 can pick a different column in row x that improves P2's payoff and lowers P1's.
            for z in range(col):
                if u_2[x, z] > u_2[x, y] and u_1[x, z] < val:
                    val = u_1[x, z]
            pi_1.append(val)

    pi_2 = []
    for x in range(row):
        for y in range(col):
            val = u_2[x, y]
            # For P2: check if P1 can pick a different row in column y that improves P1's payoff and lowers P2's.
            for z in range(row):
                if u_1[z, y] > u_1[x, y] and u_2[z, y] < val:
                    val = u_2[z, y]
            pi_2.append(val)

    return pi_1, pi_2

def pareto(x_values, y_values):
    """
    Given two lists (x_values, y_values), return the Pareto frontier as
    performance pairs, maximizing both coordinates.
    
    The algorithm:
      1. Combine the two lists into (x,y) pairs.
      2. Sort them descending (first by x, then by y).
      3. A single pass collects those pairs where y is strictly improved.
    """
    points = list(zip(x_values, y_values))
    points.sort(key=lambda p: (p[0], p[1]), reverse=True)
    pareto_points = []
    best_y = float('-inf')
    for x, y in points:
        if y > best_y:
            pareto_points.append((x, y))
            best_y = y
    return pareto_points

def optimin(u_1, u_2, pi_1, pi_2):
    """
    Return the 1-indexed (row, col) coordinates of the Pareto-optimal
    performance pairs, recovered directly from the flattened lists.
    """
    row = u_1.rows
    col = u_1.cols
    # Compute the Pareto frontier of performance pairs.
    frontier = pareto(pi_1, pi_2)
    frontier_set = set(frontier)
    # Recover 1-indexed coordinates from the flattened lists.
    coords = [(i // col + 1, i % col + 1)
              for i, pair in enumerate(zip(pi_1, pi_2))
              if pair in frontier_set]
    return coords


def _flat_index(profile, action_sizes):
    idx = 0
    for action, size in zip(profile, action_sizes):
        idx = idx * size + action
    return idx


def _iter_profiles(action_sizes):
    profiles = []

    def rec(player, current):
        if player == len(action_sizes):
            profiles.append(tuple(current))
            return
        for action in range(action_sizes[player]):
            current.append(action)
            rec(player + 1, current)
            current.pop()

    rec(0, [])
    return profiles


def _dominates(a, b):
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def nplayer_performance(action_sizes, payoffs, profile):
    """
    Pure-strategy n-player performance vector.

    For player i, start from u_i(profile), then consider every unilateral
    strict improvement by every other player j.  Player i's performance is the
    worst payoff player i can receive after such a profitable unilateral move.
    """
    n = len(action_sizes)
    idx = _flat_index(profile, action_sizes)
    u = [payoffs[player][idx] for player in range(n)]
    pi = list(u)
    for harmed_player in range(n):
        val = u[harmed_player]
        for deviator in range(n):
            if deviator == harmed_player:
                continue
            for alt_action in range(action_sizes[deviator]):
                if alt_action == profile[deviator]:
                    continue
                alt_profile = list(profile)
                alt_profile[deviator] = alt_action
                alt_idx = _flat_index(alt_profile, action_sizes)
                if payoffs[deviator][alt_idx] > u[deviator] and payoffs[harmed_player][alt_idx] < val:
                    val = payoffs[harmed_player][alt_idx]
        pi[harmed_player] = val
    return u, pi


def nplayer_optimin(action_sizes, payoffs):
    """
    Exact pure-strategy Optimin frontier for finite n-player games.

    action_sizes is a list such as [2, 2, 2]. payoffs is a list of flat payoff
    vectors, one per player, in row-major profile order.
    """
    action_sizes = [int(x) for x in action_sizes]
    expected = 1
    for size in action_sizes:
        expected *= size
    if len(payoffs) != len(action_sizes):
        raise ValueError("payoffs must contain one flat vector per player.")
    clean_payoffs = []
    for player, vec in enumerate(payoffs):
        if len(vec) != expected:
            raise ValueError(f"player {player + 1} payoff vector must have {expected} entries.")
        clean_payoffs.append(list(vec))

    records = []
    for profile in _iter_profiles(action_sizes):
        u, pi = nplayer_performance(action_sizes, clean_payoffs, profile)
        records.append({"profile": profile, "u": u, "pi": pi})

    frontier = []
    for idx, record in enumerate(records):
        if not any(j != idx and _dominates(other["pi"], record["pi"]) for j, other in enumerate(records)):
            frontier.append(record)
    return frontier

if __name__ == "__main__":
    start_time = time.time()

    # Traveler's Dilemma example:
    def h(i, j):
        # Note: Using sympy.Min and sign; i and j are integers.
        return Min(i+2, j+2) + 97 * sign(j - i)

    def g(i, j):
        return Min(i+2, j+2) + 97 * sign(i - j)

    # Create 99x99 matrices for Traveler's Dilemma.
    TD1 = Matrix(99, 99, h)
    TD2 = Matrix(99, 99, g)

    # Choose the matrices to use.
    U_1 = TD1
    U_2 = TD2

    # Compute performance values.
    pi_1, pi_2 = performance_function(U_1, U_2)
    # Compute the Pareto-optimal Optimin coordinates.
    coords = optimin(U_1, U_2, pi_1, pi_2)

    print("Optimin coordinates:")
    for (x, y) in coords:
        # (x,y) are 1-indexed; subtract 1 to access the original matrices.
        print(f"Optimin coordinate: (x={x}, y={y}), original payoff = ({U_1[x-1, y-1]}, {U_2[x-1, y-1]})")

    print("Done. Computation took %.6f seconds" % (time.time() - start_time))
