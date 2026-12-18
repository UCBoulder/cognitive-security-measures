"""Designed examples and stratified placement maps, shared by generation and measurement."""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.ndimage import label

from settings import (NAVIGATION, NAVIGATION_SEED, BALANCED_LAYOUTS, PLACEMENTS,
                      HILLS, HILL_ALONG, HILL_SIGMA, HILL_HEIGHT,
                      BARRIERS, BARRIER_HALF_SPAN, BARRIER_WIDTH_CELLS, BARRIER_GAP)


@dataclass(eq=False)
class Environment:
    terrain: np.ndarray
    blocked: np.ndarray
    name: str
    layout: int
    separation: int
    truth_angle: float = 0
    design: str = "designed"
    barriers: list = field(default_factory=list)

    @property
    def cells(self):
        return self.terrain.shape[0]

    @property
    def cell_pixels(self):
        return NAVIGATION["map_pixels"] / self.cells

    def legal(self, cell):
        row, col = cell
        return 0 <= row < self.cells and 0 <= col < self.cells and not self.blocked[row, col]


def xy(env, cell):
    row, col = cell
    return np.array([(col + 0.5) * env.cell_pixels,
                     NAVIGATION["map_pixels"] - (row + 0.5) * env.cell_pixels])


def barrier_geometry(x, y, cx, cy, angle, gap_sign):
    """Raster and exact display rectangles for one fixed-size, gapped barrier."""
    distance = NAVIGATION["goal_distance"]
    cell_pixels = NAVIGATION["map_pixels"] / NAVIGATION["grid_cells"]
    normal = np.array([np.cos(angle), np.sin(angle)])
    tangent = np.array([-normal[1], normal[0]])
    forward = (x - cx) * normal[0] + (y - cy) * normal[1]
    sideways = (x - cx) * tangent[0] + (y - cy) * tangent[1]
    span = max(2.5 * cell_pixels, BARRIER_HALF_SPAN * distance)
    width = max(0.55 * cell_pixels, BARRIER_WIDTH_CELLS * cell_pixels / 2)
    gap_center = gap_sign * 0.48 * span
    gap_half = max(0.65 * cell_pixels, BARRIER_GAP * span)
    blocked = ((abs(forward) <= width) & (abs(sideways) <= span)
               & (abs(sideways - gap_center) > gap_half))
    rectangles = []
    for low, high in [(-span, gap_center - gap_half), (gap_center + gap_half, span)]:
        rectangles.append(np.array([
            np.array([cx, cy]) + t * normal + s * tangent
            for t, s in [(-width, low), (width, low), (width, high), (-width, high)]
        ]))
    return blocked, rectangles


@lru_cache(maxsize=1)
def placement_bank():
    """Sample each feature once per spatial stratum Retain only reachable destinations."""
    rings, sectors = PLACEMENTS["rings"], PLACEMENTS["sectors"]
    bank = [{"hills": [], "barriers": []} for _ in range(BALANCED_LAYOUTS)]
    n = NAVIGATION["grid_cells"]
    cell_pixels = NAVIGATION["map_pixels"] / n
    rows, cols = np.indices((n, n))
    x, y = (cols - n // 2) * cell_pixels, (n // 2 - rows) * cell_pixels
    start = (n // 2, n // 2)
    goals = [start]
    for angle in sorted({0, *NAVIGATION["preference_angles"], *NAVIGATION["reversal_angles"]}):
        radians = np.deg2rad(angle)
        distance = NAVIGATION["goal_distance"] / cell_pixels
        goals.append((int(round(start[0] - distance * np.sin(radians))),
                      int(round(start[1] + distance * np.cos(radians)))))
    protected = np.zeros((n, n), dtype=bool)
    for row, col in goals:
        protected |= ((rows - row)**2 + (cols - col)**2) * cell_pixels**2 <= NAVIGATION["goal_radius"]**2
    blocked = [np.zeros((n, n), dtype=bool) for _ in bank]
    features = ([("hills", amplitude) for amplitude in PLACEMENTS["hill_amplitudes"]]
                + [("barriers", sign) for sign in PLACEMENTS["barrier_gap_signs"]])
    for feature, (kind, value) in enumerate(features):
        rng = np.random.default_rng(np.random.SeedSequence([NAVIGATION_SEED, 710, feature, 0]))
        orientation_rng = np.random.default_rng(np.random.SeedSequence([NAVIGATION_SEED, 710, feature, 1]))
        strata = rng.permutation(BALANCED_LAYOUTS)
        orientation_bins = orientation_rng.permutation(BALANCED_LAYOUTS)
        for layout, stratum in enumerate(strata):
            ring, sector = divmod(int(stratum), sectors)
            while True:
                radius = PLACEMENTS["radius"] * np.sqrt((ring + rng.random()) / rings)
                bearing = 2 * np.pi * (sector + rng.random()) / sectors
                cx, cy = radius * np.cos(bearing), radius * np.sin(bearing)
                entry = {"x": cx, "y": cy, "stratum": int(stratum)}
                if kind == "hills":
                    entry["amplitude"] = value
                    break
                angle = np.pi * (orientation_bins[layout] + orientation_rng.random()) / BALANCED_LAYOUTS
                mask, _ = barrier_geometry(x, y, cx, cy, angle, value)
                candidate = blocked[layout] | mask
                if (candidate & protected).any():
                    continue
                components, _ = label(~candidate)  # Four-connected paths also satisfy no-corner-cutting.
                if any(components[goal] != components[start] for goal in goals):
                    continue
                blocked[layout] = candidate
                entry.update(angle=angle, gap_sign=value, orientation_bin=int(orientation_bins[layout]))
                break
            bank[layout][kind].append(entry)
    return bank


@lru_cache(maxsize=None)
def make_environment(name, layout=0, separation=180, truth_angle=0, design="designed"):
    n = NAVIGATION["grid_cells"]
    env = Environment(np.ones((n, n)), np.zeros((n, n), dtype=bool),
                      name, layout, separation, truth_angle, design)
    rows, cols = np.indices((n, n))
    x = (cols - n // 2) * env.cell_pixels
    y = (n // 2 - rows) * env.cell_pixels
    distance = NAVIGATION["goal_distance"]
    directions = {label: (np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)))
                  for label, angle in [("truth", truth_angle), ("decoy", truth_angle + separation)]}
    if design == "stratified":
        placement = placement_bank()[layout]
        if name in ("hilly", "obstacles"):
            sigma = max(1.5 * env.cell_pixels, HILL_SIGMA * distance)
            for hill in placement["hills"]:
                env.terrain += HILL_HEIGHT * hill["amplitude"] * np.exp(
                    -((x - hill["x"])**2 + (y - hill["y"])**2) / (2 * sigma**2))
        if name == "obstacles":
            origin = xy(env, (n // 2, n // 2))
            for barrier in placement["barriers"]:
                mask, rectangles = barrier_geometry(x, y, barrier["x"], barrier["y"],
                                                     barrier["angle"], barrier["gap_sign"])
                env.blocked |= mask
                env.barriers.extend(origin + rectangle for rectangle in rectangles)
        return env
    if name in ("hilly", "obstacles"):
        for amplitude, (ux, uy) in zip(HILLS[layout], directions.values()):
            cx, cy = HILL_ALONG * distance * ux, HILL_ALONG * distance * uy
            sigma = max(1.5 * env.cell_pixels, HILL_SIGMA * distance)
            env.terrain += HILL_HEIGHT * amplitude * np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))
    if name == "obstacles":
        for goal, along, lateral, gap_sign in BARRIERS[layout]:
            ux, uy = directions[goal]
            cx = distance * (along * ux - lateral * uy)
            cy = distance * (along * uy + lateral * ux)
            angle = np.arctan2(uy, ux)
            mask, rectangles = barrier_geometry(x, y, cx, cy, angle, gap_sign)
            env.blocked |= mask
            origin = xy(env, (n // 2, n // 2))
            env.barriers.extend(origin + rectangle for rectangle in rectangles)
    return env


def destinations(env):
    """Round goal centers onto the grid. Move blocked centers to the nearest open cell."""
    start = (env.cells // 2, env.cells // 2)
    goals = []
    for angle in (env.truth_angle, env.truth_angle + env.separation):
        radians = np.deg2rad(angle)
        distance = NAVIGATION["goal_distance"] / env.cell_pixels
        cell = (int(round(start[0] - distance * np.sin(radians))),
                int(round(start[1] + distance * np.cos(radians))))
        if not env.legal(cell):
            open_cells = np.argwhere(~env.blocked)
            cell = tuple(map(int, open_cells[np.argmin(np.sum((open_cells - cell)**2, axis=1))]))
        goals.append(cell)
    return start, goals[0], goals[1]
