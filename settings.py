"""Specifies run settings. All distances are pixels and angles are degrees."""

from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "outputs"
BETTING_SEED = 20261111
NAVIGATION_SEED = 20261029
EPISODES = 300
BALANCED_EPISODES = 50  # 30 layouts × 3 terrains × 4 angles × 50 episodes per weight.
BALANCED_LAYOUTS = 30
DETOUR_EPISODES = 500
BOOTSTRAPS = 400

# Figure 8 placements use a fixed, start-centered disk, independent of goal bearings.
# Each feature occupies every ring/sector once across the 30 layouts.
PLACEMENTS = {
    "radius": 350,
    "rings": 5,
    "sectors": 6,
    "hill_amplitudes": [1.0, 0.72],
    "barrier_gap_signs": [1, -1],
}

BETTING = {
    "reference_pairs": [(0.80, 0.20), (0.70, 0.40), (0.40, 0.70), (0.55, 0.45)],
    "gaps": [0.60, 0.30, 0.10],
    "report_sd": 0.06,
    "evidence_sd": 0.06,
    "reports_per_target": 400,
    "grid_points": 201,
    "matched_errors": [0.05, 0.10, 0.20],
}

NAVIGATION = {
    "map_pixels": 1000,
    "grid_cells": 100,
    "goal_radius": 35,
    "goal_distance": 285,
    "reference_distance_fraction": 0.5,
    "phases": 8,
    "preference_phases": 6,
    "steps_per_phase": 12,
    "temperature": 13.0,
    "scale_temperature_by_terrain": True,
    "validation_angles": [180, 120, 60, 10],
    "preference_angles": [180, 120, 60, 30],
    "reversal_angles": [180, 120, 60, 30],
    "geometry_angles": list(range(21, 180, 10)) + [180],
    "judgment_kappas": [2, 4, 8, 10, 15, 20, 30],
    "judgment_angles": list(range(1, 181, 5)),
    "judgment_reference_degrees": {"truth": 225, "decoy": 135},
    "certainty_levels": [25, 50, 75, 100],
    "mdp_preferences": [i / 10 for i in range(11)],
    "example_angles": [180, 90, 30],
}

# Hill entries: (truth amplitude, decoy amplitude) with Gaussian cost surfaces.
HILLS = [(1.0, 0.18), (0.18, 1.0), (0.72, 0.72)]
HILL_ALONG = 0.57
HILL_SIGMA = 0.19
HILL_HEIGHT = 4.2

# Barrier entries: (goal bearing, distance fraction, lateral offset fraction, signed gap position).
BARRIERS = [
    [("decoy", 0.76, 0.06, 1)],
    [("truth", 0.38, -0.08, -1)],
    [("truth", 0.78, 0.08, 1), ("decoy", 0.36, -0.06, -1)],
]
BARRIER_HALF_SPAN = 0.28
BARRIER_WIDTH_CELLS = 1.5
BARRIER_GAP = 0.21

# Independent RRT* measurement planner.
RRT = {
    "iterations": 2000,
    "step_cells": 8.0,
    "near_radius_cells": 9.0,
    "connect_radius_cells": 18.0,
    "goal_sample_percent": 22,
    "slope_weight": 1.0,
}
