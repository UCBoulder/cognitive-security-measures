"""Forward generators only"""

import numpy as np

from planning import neighbors, movement_cost
from settings import NAVIGATION


def reported_probabilities(targets, count, sd, rng):
    """Share reporting errors across target probabilities and reference gaps."""
    noise = rng.normal(0, sd, count)
    return np.clip(np.asarray(targets)[:, None] + noise, 0, 1)


def reported_headings(target, kappa, count, rng):
    return rng.vonmises(target, kappa, count)


def mdp_trajectory(env, start, values, preferences, rng, steps, temperature, stop_on_arrival=False):
    """Sample movements from immediate cost plus weighted truth/decoy grid costs."""
    current = start
    paths = []
    # Reserve a draw per phase/step to pair episodes across preference conditions.
    draws = rng.random((len(preferences), steps))
    for phase, preference in enumerate(preferences):
        if preference == 1:
            field = values[0]
            stopping_fields = [values[0]]
        elif preference == 0:
            field = values[1]
            stopping_fields = [values[1]]
        else:
            field = preference * values[0] + (1 - preference) * values[1]
            stopping_fields = values
        if stop_on_arrival and any(goal[current] <= 0 for goal in stopping_fields):
            break
        path = [current]
        for step in range(steps):
            if any(goal[current] <= 0 for goal in stopping_fields):
                break
            candidates = list(neighbors(env, current))
            costs = np.array([movement_cost(env, current, cell) + field[cell] for cell in candidates])
            finite = np.isfinite(costs)
            candidates = [cell for cell, keep in zip(candidates, finite) if keep]
            costs = costs[finite]
            if not len(costs):
                break
            # One temperature for all actions, scaled by the current cell's
            # terrain cost density (flat = 1), independently of preference or GDP.
            local_temperature = temperature
            if NAVIGATION["scale_temperature_by_terrain"]:
                local_temperature *= float(env.terrain[current])
            weights = np.exp(-(costs - costs.min()) / local_temperature)
            cumulative = np.cumsum(weights / weights.sum())
            choice = min(int(np.searchsorted(cumulative, draws[phase, step], side="right")), len(candidates) - 1)
            current = candidates[choice]
            path.append(current)
        paths.append(path)
    return paths


def arrival_trajectory(env, start, values, preference, rng, steps, temperature):
    """Hold preference constant until arrival."""
    if preference == 1:
        targets = [values[0]]
    elif preference == 0:
        targets = [values[1]]
    else:
        targets = values
    current = start
    paths = []
    while not any(target[current] <= 0 for target in targets):
        path = mdp_trajectory(env, current, values, [preference], rng, steps, temperature)[0]
        paths.append(path)
        current = path[-1]
    return paths


def arrival_reversal(env, start, values, rng, steps, temperature):
    """Reach decoy, then switch to truth, starting a new phase at the switch."""
    paths, preferences = [], []
    current = start
    for preference in (0.0, 1.0):
        leg = arrival_trajectory(env, current, values, preference, rng, steps, temperature)
        paths.extend(leg)
        preferences.extend([preference] * len(leg))
        if leg:
            current = leg[-1][-1]
    return paths, preferences
