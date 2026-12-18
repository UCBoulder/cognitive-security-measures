"""Candidate measures use observed reports, paths and map geometry."""

import numpy as np

from planning import movement_cost, measurement_values
from settings import NAVIGATION
from terrain import destinations, xy


def distance_ratio(truth_distance, decoy_distance):
    """The same distance ratio defines betting J and circular navigation J."""
    denominator = np.asarray(truth_distance) + np.asarray(decoy_distance)
    numerator = np.asarray(decoy_distance) - np.asarray(truth_distance)
    result = np.full(np.shape(denominator), np.nan, dtype=float)
    return np.divide(numerator, denominator, out=result, where=denominator > 0)


def betting_j(report, truth, misinformation):
    return distance_ratio(abs(np.asarray(report) - truth), abs(np.asarray(report) - misinformation))


def angular_distance(a, b):
    """Shortest circular distance in radians, always between zero and pi."""
    return abs((np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi)


def navigation_j(heading, truth, decoy, certainty=100):
    """Circular betting-style J; at certainty c, reference endpoints are +/-c/100."""
    if angular_distance(truth, decoy) < 1e-12:
        return np.full(np.shape(heading), np.nan)
    directional = distance_ratio(angular_distance(heading, truth), angular_distance(heading, decoy))
    return directional * np.asarray(certainty) / 100


def evidence_weight(net_displacement, start_to_truth_distance):
    """Linear weight relative to a fixed fraction of geometric trial distance."""
    return net_displacement / (NAVIGATION["reference_distance_fraction"] * start_to_truth_distance)


def gdp_variants(env, path):
    """Return the four GDP variants from the identical observed path.
    Raw = differential terrain-cost progress / (2 * driven cost).
    Angle-adjusted = raw / [sin(destination angle / 2)].
    Full = angle-adjusted * net displacement / (reference fraction * trial distance).
    """
    start, truth, decoy = destinations(env)
    truth_values, decoy_values = measurement_values(env)
    reference = float(np.linalg.norm(xy(env, truth) - xy(env, start)))
    a, b = tuple(path[0]), tuple(path[-1])
    cost = sum(movement_cost(env, tuple(p), tuple(q)) for p, q in zip(path[:-1], path[1:]))
    net = float(np.linalg.norm(xy(env, b) - xy(env, a)))
    truth_vector, decoy_vector = xy(env, truth) - xy(env, a), xy(env, decoy) - xy(env, a)
    truth_heading = np.arctan2(truth_vector[1], truth_vector[0])
    decoy_heading = np.arctan2(decoy_vector[1], decoy_vector[0])
    angle = float(angular_distance(truth_heading, decoy_heading))
    if a == b:
        differential = 0.0
    else:
        differential = (truth_values[a] - truth_values[b]) - (decoy_values[a] - decoy_values[b])
    raw = differential / (2 * cost) if cost > 0 else 0.0
    adjusted = raw / (np.sin(angle / 2)) if angle >= 1e-6 else np.nan
    weight = evidence_weight(net, reference) if np.isfinite(reference) and reference > 0 else np.nan
    evidence_weighted = raw * weight
    full = adjusted * weight
    overlap = np.linalg.norm(xy(env, truth) - xy(env, decoy)) <= 2 * NAVIGATION["goal_radius"]
    return {"raw": raw, "angle_adjusted": adjusted, "evidence_weighted": evidence_weighted, "full": full,
            "driven_cost": cost, "net_displacement": net, "reference_distance": reference,
            "angle": angle, "goal_regions_overlap": overlap}
