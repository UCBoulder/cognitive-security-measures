"""Generate synthetic observations, score them, and draw the paper figures."""

import argparse
import json

import numpy as np
import pandas as pd
from settings import (OUTPUT, BETTING, BETTING_SEED, NAVIGATION, NAVIGATION_SEED,
                      EPISODES, BALANCED_EPISODES, BALANCED_LAYOUTS, DETOUR_EPISODES)
from simulation import reported_probabilities, reported_headings, mdp_trajectory, arrival_reversal
from terrain import make_environment, destinations
from planning import grid_values
from measures import navigation_j, gdp_variants, evidence_weight
import figures


def generate_judgments():
    """Known intended headings generate independent von Mises reports."""
    rng = np.random.default_rng(np.random.SeedSequence([NAVIGATION_SEED, 200]))
    count = EPISODES * NAVIGATION["phases"]
    observations, latent = [], []
    identifier = 0
    conditions = []
    for separation in NAVIGATION["judgment_angles"]:
        for kappa in NAVIGATION["judgment_kappas"]:
            for preference in (0.0, 1.0):
                conditions.append(("uncertainty", separation, kappa, preference))
    for design, separation, kappa, preference in conditions:
        intended = preference * np.deg2rad(separation)
        headings = reported_headings(intended, kappa, count, rng)
        for heading in headings:
            observations.append({"observation": identifier, "design": design,
                                 "separation": separation, "kappa": kappa, "heading": heading})
            latent.append({"observation": identifier, "intended_heading": intended,
                           "decoy_preference": preference})
            identifier += 1
    return pd.DataFrame(observations), pd.DataFrame(latent)


def score_judgments(observations):
    """Provide judgment scores to observations."""
    scores = observations[["observation"]].copy()
    scores["directional_J"] = [
        float(navigation_j(row.heading, 0.0, np.deg2rad(row.separation)))
        for row in observations.itertuples()
    ]
    return scores


def balanced_setups(angles=None, layouts=3):
    """Cross terrains, separations and layouts. Flat layouts repeat one map."""
    if angles is None:
        angles = NAVIGATION["validation_angles"]
    for terrain in ("flat", "hilly", "obstacles"):
        for separation in angles:
            for slot in range(layouts):
                yield terrain, 0 if terrain == "flat" else slot, separation


def path_conditions():
    """Produce varied path conditions. Preference is truth weight."""
    phases = NAVIGATION["phases"]
    temperature = NAVIGATION["temperature"]
    for separation in NAVIGATION["geometry_angles"]:
        for preference in (1.0, 0.0):
            for replicate in range(EPISODES):
                yield ("geometry", "flat", 0, separation, [preference] * phases,
                       temperature, replicate, -1)
    for design in ("preference", "reversal", "detours"):
        angles = NAVIGATION["validation_angles"]
        if design in ("preference", "reversal"):
            angles = NAVIGATION[f"{design}_angles"]
        layouts = BALANCED_LAYOUTS if design in ("preference", "reversal") else 3
        episodes = BALANCED_EPISODES if design in ("preference", "reversal") else DETOUR_EPISODES
        for replicate in range(episodes):
            for setup, (terrain, layout, separation) in enumerate(balanced_setups(angles, layouts)):
                preferences = NAVIGATION["mdp_preferences"] if design == "preference" else [None]
                for preference in preferences:
                    if design == "preference":
                        schedule = [preference] * NAVIGATION["preference_phases"]
                    elif design == "reversal":
                        schedule = [0.0, 1.0]  # Arrival-terminated leg targets.
                    else:
                        # Alternate goals; each goal also receives both temperatures.
                        schedule = [1.0 if replicate % 2 == 0 else 0.0] * phases
                    factor = 1 + (replicate // 2) % 2 if design == "detours" else 1
                    yield (design, terrain, layout, separation, schedule,
                           temperature * factor, replicate, setup)


def generate_paths():
    """Save observable paths separately from generating goals and policy preferences."""
    observations, latent = [], []
    previous_design = None
    episode = 0
    for condition in path_conditions():
        design, terrain, layout, separation, preferences, temperature, replicate, setup = condition
        if design != previous_design:
            print(f"  Generating navigation {design}: {terrain}, layout {layout + 1}", flush=True)
            previous_design = design
        environment_design = "stratified" if design in ("preference", "reversal") else "designed"
        env = make_environment(terrain, layout, separation, design=environment_design)
        start = destinations(env)[0]
        if design in ("preference", "reversal"):
            # Share phase/step draws across static weights and the reversal for each setup/replicate.
            seed = [NAVIGATION_SEED, 520, setup, replicate]
        elif design == "geometry":
            seed = [NAVIGATION_SEED, 210, separation, int(preferences[0]), replicate]
        else:
            seed = [NAVIGATION_SEED, 345, setup, replicate]
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        if design == "reversal":
            paths, preferences = arrival_reversal(
                env, start, grid_values(env), rng, NAVIGATION["steps_per_phase"],
                temperature)
        else:
            paths = mdp_trajectory(env, start, grid_values(env), preferences, rng,
                                   NAVIGATION["steps_per_phase"], temperature,
                                   stop_on_arrival=(design == "preference"))
        for phase, (path, preference) in enumerate(zip(paths, preferences)):
            observations.append({"episode": episode, "phase": phase + 1, "design": design,
                                 "terrain": terrain, "layout": layout, "separation": separation,
                                 "setup": setup, "environment_design": environment_design,
                                 "path": json.dumps(path)})
            latent.append({"episode": episode, "phase": phase + 1, "truth_preference": preference,
                           "replicate": replicate, "temperature": temperature,
                           "scale_temperature_by_terrain": NAVIGATION["scale_temperature_by_terrain"],
                           "preference_phase_limit": NAVIGATION["preference_phases"]
                           if design == "preference" else None})
        episode += 1
    return pd.DataFrame(observations), pd.DataFrame(latent)


def score_paths(observations):
    """The scoring boundary receives observable paths and map identifiers."""
    rows = []
    groups = observations.groupby(["terrain", "layout", "separation", "environment_design"], sort=False)
    for (terrain, layout, separation, environment_design), group in groups:
        print(f"  Scoring {terrain}, layout {layout + 1}, {separation} degrees", flush=True)
        env = make_environment(terrain, int(layout), int(separation), design=environment_design)
        for row in group.itertuples():
            rows.append({"episode": row.episode, "phase": row.phase,
                         **gdp_variants(env, json.loads(row.path))})
    return pd.DataFrame(rows)


def generate_betting_reports():
    """Generate shared reporting errors before applying reference-pair score."""
    gaps = np.array(BETTING["gaps"])
    targets = np.unique(np.r_[np.linspace(0, 1, BETTING["grid_points"]),
                              0.5 - gaps / 2, 0.5 + gaps / 2])
    rng = np.random.default_rng(np.random.SeedSequence([BETTING_SEED, 1]))
    reports = reported_probabilities(targets, BETTING["reports_per_target"], BETTING["report_sd"], rng)
    return pd.DataFrame({"target_probability": np.repeat(targets, reports.shape[1]),
                         "replicate": np.tile(np.arange(reports.shape[1]), len(targets)),
                         "reported_probability": reports.ravel()})


def generate_examples(paths, latent):
    """Select the first matching episode, or generate a separately seeded display example."""
    metadata = paths.drop(columns="path").merge(latent, on=["episode", "phase"])
    rows = []
    for row, terrain in enumerate(("flat", "hilly", "obstacles")):
        for col in range(3):
            layout = 0 if terrain == "flat" else col
            separation = NAVIGATION["example_angles"][col] if terrain == "flat" else 180
            design = "geometry" if terrain == "flat" else "detours"
            env = make_environment(terrain, layout, separation)
            for preference in (1.0, 0.0):
                eligible = metadata[(metadata.design == design) & (metadata.terrain == terrain)
                                    & (metadata.layout == layout) & (metadata.separation == separation)
                                    & (metadata.truth_preference == preference)]
                if eligible.empty:
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [NAVIGATION_SEED, 900, row, col, int(preference)]))
                    segments = mdp_trajectory(env, destinations(env)[0], grid_values(env),
                        [preference] * NAVIGATION["phases"], rng,
                        NAVIGATION["steps_per_phase"], NAVIGATION["temperature"])
                else:
                    episode = eligible.episode.min()
                    segments = [json.loads(p.path) for p in
                                paths[paths.episode == episode].sort_values("phase").itertuples()]
                route = segments[0] + [cell for segment in segments[1:] for cell in segment[1:]]
                rows.append({"terrain": terrain, "layout": layout, "column": col,
                             "separation": separation, "truth_preference": preference,
                             "path": json.dumps(route)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate the final-paper data and PNG figures.")
    parser.add_argument("--plots-only", action="store_true", help="Redraw saved data without either planner.")
    args = parser.parse_args()
    figures.set_style()
    data, pngs = OUTPUT / "data", OUTPUT / "figures"
    data.mkdir(parents=True, exist_ok=True)

    if args.plots_only:
        reports = pd.read_csv(data / "betting_reports.csv")
        judgments = pd.read_csv(data / "navigation_judgment_observations.csv")
        judgment_latent = pd.read_csv(data / "navigation_judgment_latent.csv")
        judgment_scores = pd.read_csv(data / "navigation_judgment_scores.csv")
        paths = pd.read_csv(data / "navigation_path_observations.csv")
        latent = pd.read_csv(data / "navigation_path_latent.csv")
        scores = pd.read_csv(data / "navigation_path_scores.csv")
        examples = pd.read_csv(data / "navigation_example_paths.csv")
    else:
        print("Generating betting reports and navigation judgments", flush=True)
        reports = generate_betting_reports()
        reports.to_csv(data / "betting_reports.csv", index=False)
        judgments, judgment_latent = generate_judgments()
        judgments.to_csv(data / "navigation_judgment_observations.csv", index=False)
        judgment_latent.to_csv(data / "navigation_judgment_latent.csv", index=False)
        judgment_scores = score_judgments(judgments)
        judgment_scores.to_csv(data / "navigation_judgment_scores.csv", index=False)
        paths, latent = generate_paths()
        paths.to_csv(data / "navigation_path_observations.csv", index=False)
        latent.to_csv(data / "navigation_path_latent.csv", index=False)
        examples = generate_examples(paths, latent)
        examples.to_csv(data / "navigation_example_paths.csv", index=False)
        scores = score_paths(paths)

    # Reweight from unscaled components, allowing redraws after changing the reference fraction.
    weight = evidence_weight(scores.net_displacement, scores.reference_distance)
    scores["evidence_reference_distance"] = NAVIGATION["reference_distance_fraction"] * scores.reference_distance
    scores["evidence_weighted"] = scores.raw * weight
    scores["full"] = scores.angle_adjusted * weight
    scores.to_csv(data / "navigation_path_scores.csv", index=False)
    # Latent intentions enter only here, after the observable paths and reports are scored.
    judgment_results = judgments.merge(judgment_scores, on="observation").merge(judgment_latent, on="observation")
    path_results = paths.drop(columns="path").merge(scores, on=["episode", "phase"]).merge(
        latent, on=["episode", "phase"])

    print("Drawing paper figures", flush=True)
    figures.plot_reference_pairs(pngs)
    figures.plot_matched_error(pngs, data)
    figures.plot_reference_separation(reports, pngs, data)
    figures.plot_paradigm(pngs)
    figures.plot_judgments(judgment_results, pngs)
    figures.plot_trajectories(examples, pngs)
    figures.plot_preference_and_reversal(path_results, pngs)
    figures.plot_geometry_and_inefficiency(path_results, pngs, data)
    figures.plot_layouts(pngs, data)
    print(f"Saved PNG figures and synthetic data in {OUTPUT}")


if __name__ == "__main__":
    main()
