"""Dijkstra grid fields generate actions. Separate continuous RRT* trees score GDP."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import random

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from settings import NAVIGATION, RRT


def neighbors(env, cell):
    row, col = cell
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            target = (row + dr, col + dc)
            if not env.legal(target):
                continue
            if dr and dc and (not env.legal((row + dr, col)) or not env.legal((row, col + dc))):
                continue
            yield target


def movement_cost(env, source, target):
    if source == target:
        return 0.0
    length = np.linalg.norm(np.subtract(target, source)) * env.cell_pixels
    return float(length * (env.terrain[source] + env.terrain[target]) / 2)


@lru_cache(maxsize=None)
def grid_values(env):
    """Exact eight-neighbor shortest costs to each circular goal, for the MDP only."""
    from terrain import destinations

    n = env.cells
    graph_rows, graph_cols, costs = [], [], []
    for row in range(n):
        for col in range(n):
            if not env.legal((row, col)):
                continue
            for target in neighbors(env, (row, col)):
                graph_rows.append(row * n + col)
                graph_cols.append(target[0] * n + target[1])
                costs.append(movement_cost(env, (row, col), target))
    graph = csr_matrix((costs, (graph_rows, graph_cols)), shape=(n * n, n * n))
    rows, cols = np.indices((n, n))
    fields = []
    for goal in destinations(env)[1:]:
        disk = ((rows - goal[0])**2 + (cols - goal[1])**2) * env.cell_pixels**2
        seeds = np.flatnonzero((disk <= NAVIGATION["goal_radius"]**2) & ~env.blocked)
        field = dijkstra(graph, directed=True, indices=seeds).min(axis=0).reshape(n, n)
        fields.append(field)
    return tuple(fields)


def valid_segment(env, a, b):
    """Check the entire continuous edge against map bounds and obstacle cells."""
    if np.any(np.minimum(a, b) < 0.5) or np.any(np.maximum(a, b) > env.cells - 0.5):
        return False
    count = max(2, math.ceil(np.linalg.norm(b - a) / 0.35) + 1)
    points = np.linspace(a, b, count)
    rows = np.clip(np.floor(points[:, 1]).astype(int), 0, env.cells - 1)
    cols = np.clip(np.floor(points[:, 0]).astype(int), 0, env.cells - 1)
    return not env.blocked[rows, cols].any()


def integrated_cost(env, a, b):
    """Terrain-weighted physical line integral, distinct from grid policy costs."""
    length = float(np.linalg.norm(b - a))
    if length < 1e-12:
        return 0.0
    if not valid_segment(env, a, b):
        return float("inf")
    count = max(2, math.ceil(length / 0.5) + 1)
    points = np.linspace(a, b, count)
    terrain = map_coordinates(env.terrain, [points[:, 1] - 0.5, points[:, 0] - 0.5],
                              order=1, mode="nearest")
    factors = np.maximum(0.01, 1 + RRT["slope_weight"] * (terrain - 1))
    return float(env.cell_pixels * trapezoid(factors, dx=length / (count - 1)))


@dataclass(eq=False)
class Node:
    position: np.ndarray
    parent: object = None
    cost: float = 0.0


class GoalCost:
    """Reusable RRT* approximation to cost-to-region."""

    def __init__(self, env, goal):
        self.env = env
        self.center = np.array([goal[1] + 0.5, goal[0] + 0.5])
        self.radius = NAVIGATION["goal_radius"] / env.cell_pixels
        description = json.dumps({"goal": list(map(int, goal)), "radius": self.radius,
                                  "cell_pixels": env.cell_pixels, "parameters": RRT}, sort_keys=True)
        signature = hashlib.sha256(description.encode() + env.terrain.tobytes() + env.blocked.tobytes())
        self.rng = random.Random(int(signature.hexdigest()[:8], 16))
        self.roots = [Node(self.center)]
        for radius in (0.55 * self.radius, 0.96 * self.radius):
            for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                point = self.center + radius * np.array([np.cos(angle), np.sin(angle)])
                if valid_segment(env, point, point):
                    self.roots.append(Node(point))
        self.nodes = list(self.roots)
        self.costs = {}
        self.grow()
        self.index = cKDTree(np.array([node.position for node in self.nodes]))

    def update_descendants(self, parent):
        for node in self.nodes:
            if node.parent is parent:
                node.cost = parent.cost + integrated_cost(self.env, parent.position, node.position)
                self.update_descendants(node)

    def grow(self):
        for _ in range(RRT["iterations"]):
            if self.rng.random() < RRT["goal_sample_percent"] / 100:
                sample = self.center
            else:
                sample = np.array([self.rng.uniform(0.5, self.env.cells - 0.5),
                                   self.rng.uniform(0.5, self.env.cells - 0.5)])
            closest = min(self.nodes, key=lambda node: np.sum((node.position - sample)**2))
            vector = sample - closest.position
            length = np.linalg.norm(vector)
            if length < 1e-8:
                continue
            point = closest.position + vector * min(1, RRT["step_cells"] / length)
            if not valid_segment(self.env, closest.position, point):
                continue
            count = len(self.nodes) + 1
            radius = max(RRT["near_radius_cells"],
                         RRT["connect_radius_cells"] * math.sqrt(math.log(count) / count))
            nearby = [node for node in self.nodes if np.sum((node.position - point)**2) <= radius**2]
            if closest not in nearby:
                nearby.append(closest)
            options = [(node.cost + integrated_cost(self.env, node.position, point), node) for node in nearby]
            options = [(cost, parent) for cost, parent in options if np.isfinite(cost)]
            if not options:
                continue
            cost, parent = min(options, key=lambda pair: pair[0])
            new = Node(point, parent, cost)
            self.nodes.append(new)
            for old in nearby:
                if old is parent or old in self.roots:
                    continue
                candidate = new.cost + integrated_cost(self.env, new.position, old.position)
                if not np.isfinite(candidate) or candidate >= old.cost:
                    continue
                ancestor = new
                while ancestor is not None and ancestor is not old:
                    ancestor = ancestor.parent
                if ancestor is None:
                    old.parent = new
                    old.cost = candidate
                    self.update_descendants(old)

    def __getitem__(self, cell):
        cell = tuple(map(int, cell))
        if cell in self.costs:
            return self.costs[cell]
        point = np.array([cell[1] + 0.5, cell[0] + 0.5])
        if not valid_segment(self.env, point, point):
            result = np.nan
        elif np.linalg.norm(point - self.center) <= self.radius:
            result = 0.0
        else:
            result = float("inf")
            for count in (12, 40, 120, len(self.nodes)):
                _, indices = self.index.query(point, k=min(count, len(self.nodes)))
                for index in np.atleast_1d(indices):
                    node = self.nodes[int(index)]
                    lower_bound = node.cost + np.linalg.norm(node.position - point) * self.env.cell_pixels
                    if lower_bound < result:
                        candidate = node.cost + integrated_cost(self.env, point, node.position)
                        if candidate < result:
                            result = candidate
                if np.isfinite(result) and count >= 40:
                    break
            if not np.isfinite(result):
                result = np.nan
        self.costs[cell] = float(result)
        return self.costs[cell]


@lru_cache(maxsize=None)
def measurement_values(env):
    from terrain import destinations

    return tuple(GoalCost(env, goal) for goal in destinations(env)[1:])
