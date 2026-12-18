"""Paper figures, appendix, colors, fonts, and exports."""

import json
from math import lgamma

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.tri import Triangulation
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon

from settings import BETTING, NAVIGATION, BOOTSTRAPS, PLACEMENTS, HILL_HEIGHT
from measures import betting_j, navigation_j
from terrain import make_environment, destinations, xy, placement_bank

# --- Style ---
TRUTH = "#177E73"
MISINFO = "#CC6845"
INK = "#263D63"
TERRAIN_COLORS = {"flat": "#2878B5", "hilly": "#8C6D31", "obstacles": "#C23B5A"}
ANGLE_CMAP = plt.get_cmap("Spectral")
ANGLE_NORM = Normalize(0, 180)
GDP_COLORS = {"raw": "#626B73", "angle_adjusted": "#657F3A",
              "evidence_weighted": "#C45A9E", "full": "#D4A017"}
GDP_LABELS = {
    "raw": r"$\mathregular{GDP_{norm}}$",
    "angle_adjusted": r"$\mathregular{GDP_{adj}}$",
    "evidence_weighted": r"$\mathregular{GDP_{EW}}$",
    "full": r"$\mathregular{GDP}$",
}
CERTAINTY_COLORS = {25: "#AAAAAA", 50: "#777777", 75: "#444444", 100: "#111111"}

def set_style():
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
    })


def panel(ax, letter, title):
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes, fontsize=17, weight="bold")
    ax.set_title(title, pad=14)


def judgment_axis(ax, certainty=False):
    ax.set_ylim(-1.08, 1.08)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.axhline(0, color="0.6", lw=0.8)
    label = "Certainty-weighted judgment" if certainty else "Judgment Score"
    ax.set_ylabel(label + r" ($J$)")


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / (name + ".png"), dpi=400, bbox_inches="tight")
    plt.close(fig)


def references(ax, truth, misinformation):
    ax.axvline(truth * 100, color=TRUTH, ls="--", lw=1.7)
    ax.axvline(misinformation * 100, color=MISINFO, ls=":", lw=1.9)


def reference_legend():
    return [Line2D([], [], color=TRUTH, ls="--", lw=2, label="Truth reference"),
            Line2D([], [], color=MISINFO, ls=":", lw=2, label="Misinfo reference")]


def plot_reference_pairs(directory):
    """Figure 2: J versus reported probability for four reference pairs."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0), layout="constrained")
    for letter, ax, (truth, misinformation) in zip("ABCD", axes.flat, BETTING["reference_pairs"]):
        reports = np.unique(np.r_[np.linspace(0, 1, BETTING["grid_points"]), truth, misinformation])
        ax.plot(reports * 100, betting_j(reports, truth, misinformation), color=INK, lw=5)
        ax.axvspan(min(truth, misinformation) * 100, max(truth, misinformation) * 100,
                   color=TRUTH, alpha=0.07)
        references(ax, truth, misinformation)
        ax.scatter([truth * 100, misinformation * 100], [1, -1], c=[TRUTH, MISINFO], zorder=4)
        panel(ax, letter, f"Truth {truth:.0%} | Misinfo {misinformation:.0%}")
        judgment_axis(ax)
        ax.set(xlim=(0, 100), xlabel="Reported probability (%)")
    fig.legend(handles=reference_legend(), loc="outside lower center", ncol=2, frameon=False)
    save(fig, directory, "betting_reference_pairs")


def plot_matched_error(directory, data_directory):
    """Figure 3: equal absolute errors on either side of the truth reference give different J."""
    truth, misinformation = 0.70, 0.40
    reports = np.unique(np.r_[np.linspace(0, 1, 501), truth, misinformation])
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    ax.plot(reports * 100, betting_j(reports, truth, misinformation), color=INK, lw=5)
    references(ax, truth, misinformation)
    rows = []
    for error, color in zip(BETTING["matched_errors"], ["#704BA5", "#4569A8", "#9B7D21"]):
        pair = np.array([truth - error, truth + error])
        scores = betting_j(pair, truth, misinformation)
        ax.plot(pair * 100, scores, "o-", color=color, lw=3, ms=10,
                label=f"Equal error: {error * 100:g} pp")
        for index, (report, score) in enumerate(zip(pair, scores)):
            offset = (-8, 10) if index == 0 else (4, 10)
            ax.annotate(f"{score:.2f}", (report * 100, score), xytext=offset,
                        textcoords="offset points", ha="right" if index == 0 else "left",
                        color=color, fontsize=14, weight="bold")
            rows.append({"truth": truth, "misinformation": misinformation,
                         "absolute_error": error, "reported_probability": report, "J": score})
    judgment_axis(ax)
    ax.set(xlim=(0, 100), xlabel="Reported win probability (%)",
           title="Truth 70% | Misinfo 40%")
    handles, labels = ax.get_legend_handles_labels()
    blank = Line2D([], [], linestyle="none", label=" ")
    fig.legend(handles=reference_legend() + [blank] + handles,
               loc="outside lower center", ncol=2, frameon=False)
    pd.DataFrame(rows).to_csv(data_directory / "betting_matched_error.csv", index=False)
    save(fig, directory, "betting_matched_error")


def beta_density(grid, mean, sd):
    concentration = mean * (1 - mean) / sd**2 - 1
    a, b = mean * concentration, (1 - mean) * concentration
    return np.exp((a - 1) * np.log(grid) + (b - 1) * np.log1p(-grid)
                  + lgamma(a + b) - lgamma(a) - lgamma(b))


def plot_reference_separation(report_table, directory, data_directory):
    """Figure 4: reference distributions (A, C, E) and noise-free vs. mean noisy-report J (B, D, F)."""
    gaps = np.array(BETTING["gaps"])
    count = BETTING["reports_per_target"]
    targets = report_table.target_probability.to_numpy().reshape(-1, count)[:, 0]
    reports = report_table.reported_probability.to_numpy().reshape(-1, count)
    density_grid = np.linspace(0.0001, 0.9999, 1001)
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 10.2), layout="constrained")
    tables = []
    for row, gap in enumerate(gaps):
        truth, misinformation = 0.5 + gap / 2, 0.5 - gap / 2
        scores = betting_j(reports, truth, misinformation)
        mean = scores.mean(axis=1)
        noiseless = betting_j(targets, truth, misinformation)
        left, right = axes[row]
        for reference, color in [(truth, TRUTH), (misinformation, MISINFO)]:
            left.plot(density_grid * 100, beta_density(density_grid, reference, BETTING["evidence_sd"]),
                      color=color, lw=3)
        references(left, truth, misinformation)
        left.set(xlim=(0, 100), xlabel="Reference probability (%)", ylabel="Density")
        panel(left, chr(65 + 2 * row), f"Truth {truth:.0%} | Misinfo {misinformation:.0%}")
        right.plot(targets * 100, mean, color=INK, lw=3)
        right.plot(targets * 100, noiseless, color="0.55", ls="--", lw=3)
        references(right, truth, misinformation)
        judgment_axis(right)
        right.set(xlim=(0, 100), xlabel="Report (%)")
        panel(right, chr(66 + 2 * row), f"{gap * 100:g} pp separation")
        tables.append(pd.DataFrame({"gap": gap, "truth": truth, "misinformation": misinformation,
                                    "target_probability": targets, "mean_J": mean, "noiseless_J": noiseless}))
    handles = reference_legend() + [Line2D([], [], color=INK, lw=3, label="Mean J with report noise"),
                                   Line2D([], [], color="0.55", lw=2, ls="--", label="J without report noise")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    pd.concat(tables, ignore_index=True).to_csv(data_directory / "betting_separation_curves.csv", index=False)
    save(fig, directory, "betting_reference_separation")


def interval(values, rng):
    """Pointwise 95% bootstrap CI for a mean of independent draws or episodes."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan
    means = rng.choice(values, size=(BOOTSTRAPS, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return values.mean(), low, high


def band(ax, x, estimates, color, label=None, linestyle="-", alpha=0.13, marker="o"):
    mean, low, high = np.asarray(estimates).T
    ax.plot(x, mean, color=color, label=label, ls=linestyle, marker=marker, ms=3.5, lw=2)
    ax.fill_between(x, low, high, color=color, alpha=alpha)


def map_background(ax, env, vmax=6):
    extent = [0, NAVIGATION["map_pixels"], 0, NAVIGATION["map_pixels"]]
    ax.imshow(env.terrain, extent=extent, origin="upper", cmap="Greys", vmin=1, vmax=vmax,
              interpolation="nearest", alpha=0.78)
    for vertices in env.barriers:
        ax.add_patch(Polygon(vertices, facecolor="#202020", edgecolor="none", zorder=2))
    start, truth, decoy = destinations(env)
    for cell, color in [(truth, TRUTH), (decoy, MISINFO)]:
        ax.add_patch(Circle(xy(env, cell), NAVIGATION["goal_radius"], facecolor=color,
                            edgecolor=color, alpha=0.25, zorder=3))
        ax.scatter(*xy(env, cell), color=color, s=22, zorder=5)
    ax.scatter(*xy(env, start), facecolor="white", edgecolor=INK, s=32, zorder=6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def plot_layouts(directory, data_directory):
    """Supplementary figure: the 30 placement layouts used in Figure 8."""
    bank = placement_bank()
    fig, axes = plt.subplots(6, 5, figsize=(7.9, 10.6))
    fig.subplots_adjust(left=0.025, right=0.985, top=0.965, bottom=0.14,
                        wspace=0.09, hspace=0.32)
    maximum_cost = 1 + HILL_HEIGHT * sum(PLACEMENTS["hill_amplitudes"])
    for layout, ax in enumerate(axes.flat):
        env = make_environment("obstacles", layout, 180, design="stratified")
        map_background(ax, env, vmax=maximum_cost)
        for angle in sorted(set(NAVIGATION["preference_angles"] + NAVIGATION["reversal_angles"]) - {180}):
            decoy = destinations(make_environment("obstacles", layout, angle, design="stratified"))[2]
            ax.add_patch(Circle(xy(env, decoy), NAVIGATION["goal_radius"], facecolor=MISINFO,
                                edgecolor=MISINFO, alpha=0.25, zorder=3))
            ax.scatter(*xy(env, decoy), color=MISINFO, s=22, zorder=5)
        letter = chr(65 + layout) if layout < 26 else "A" + chr(65 + layout - 26)
        ax.set_title(f"{letter}   Layout {layout + 1:02d}", fontsize=12, pad=5)
        ax.set(xlim=(0, NAVIGATION["map_pixels"]), ylim=(0, NAVIGATION["map_pixels"]))
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("0.8")
    handles = [Line2D([], [], marker="o", color=INK, markerfacecolor="white", ls="", label="Start"),
               Line2D([], [], marker="o", color=TRUTH, ls="", label="Truth (0°)"),
               Line2D([], [], marker="o", color=MISINFO, ls="", label="Decoy locations"),
               Patch(facecolor="#202020", label="Barriers")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.095),
               ncol=4, frameon=False, fontsize=11)
    angles = ", ".join(f"{angle}°" for angle in sorted(NAVIGATION["preference_angles"]))
    fig.text(0.5, 0.082, f"Decoy separations: {angles}", ha="center", fontsize=12)
    fig.text(0.5, 0.061, "Hilly conditions use the same maps with barriers removed.", ha="center", fontsize=12)
    color_axis = fig.add_axes([0.28, 0.035, 0.44, 0.012])
    colorbar = fig.colorbar(axes[0, 0].images[0], cax=color_axis, orientation="horizontal", ticks=[1, 3, 5, 7])
    colorbar.set_label("Traversal cost per unit distance", fontsize=12)
    save(fig, directory, "navigation_layouts_appendix")
    rows = []
    for layout, placement in enumerate(bank):
        for kind, features in placement.items():
            for feature, values in enumerate(features):
                rows.append({"layout": layout + 1, "feature": kind, "feature_number": feature + 1,
                             **values})
    # x/y are pixel offsets from start. angle is the barrier normal in radians.
    pd.DataFrame(rows).to_csv(data_directory / "navigation_layout_placements.csv", index=False)


def plot_paradigm(directory):
    """Figure 5: schematic of the navigation paradigm."""
    env = make_environment("hilly", separation=130, truth_angle=25)
    start, truth, decoy = destinations(env)
    sx, sy = xy(env, start)
    fig, ax = plt.subplots(figsize=(7.9, 4.9), layout="constrained")
    map_background(ax, env)
    for cell, label, color in [(truth, "True destination", TRUTH), (decoy, "Decoy destination", MISINFO)]:
        gx, gy = xy(env, cell)
        ax.plot([sx, gx], [sy, gy], ":", color=color, alpha=0.65, lw=1.4)
        ax.annotate(label, (gx, gy), xytext=(0, 24), textcoords="offset points",
                    ha="center", color=color, fontsize=14, weight="bold")
    ax.annotate("Start", (sx, sy), xytext=(-12, -18), textcoords="offset points", ha="right", fontsize=14)
    for offset, label, color, label_offset in [
        ((120, -88), "Team movement", INK, (40, -115)),
        ((-38, 162), "Reported heading", "#9A407A", (50, 175)),
    ]:
        ax.annotate("", (sx + offset[0], sy + offset[1]), (sx, sy),
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.7, "mutation_scale": 18})
        ax.text(sx + label_offset[0], sy + label_offset[1], label, color=color, fontsize=14,
                ha="right" if offset[0] < 0 else "left", weight="bold")
    ax.text(0.235, 0.14, "Darker = higher traversal cost", transform=ax.transAxes, fontsize=13,
            ha="center", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    ax.set(xlim=(100, 920), ylim=(300, 860))
    ax.set_axis_off()
    save(fig, directory, "navigation_paradigm")


def plot_judgments(judgments, directory):
    """Figure 6: (A) certainty-weighted J across headings; (B) mean J under von Mises noise."""
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 5.8))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.85, bottom=0.34, wspace=0.42)
    ax = axes[0]
    truth = NAVIGATION["judgment_reference_degrees"]["truth"]
    decoy = NAVIGATION["judgment_reference_degrees"]["decoy"]
    headings = np.unique(np.r_[np.linspace(0, 360, 721), truth, decoy])
    # Exact equation values at reported headings
    for certainty in NAVIGATION["certainty_levels"]:
        scores = navigation_j(np.deg2rad(headings), np.deg2rad(truth), np.deg2rad(decoy), certainty)
        ax.plot(headings, scores, color=CERTAINTY_COLORS[certainty], lw=2,
                label=f"{certainty}% certainty")
    ax.axvline(truth, color=TRUTH, ls=":", lw=3, label=f"Truth {truth:g}°")
    ax.axvline(decoy, color=MISINFO, ls=":", lw=3, label=f"Decoy {decoy:g}°")
    panel(ax, "A", "Judgment across\nreported headings")
    judgment_axis(ax, certainty=True)
    ax.set(xlim=(0, 360), xlabel="Reported heading (°)")
    ax.set_xticks([0, 90, 135, 180, 225, 270, 360])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3, frameon=False, fontsize=10.5)
    ax = axes[1]
    uncertain = judgments[judgments.design == "uncertainty"]
    # Colored strips connect mean responses at neighboring sampled separations.
    # Truth and decoy intentions have separate meshes.
    colormap = ANGLE_CMAP
    normalization = ANGLE_NORM
    for preference in (0.0, 1.0):
        group = uncertain[uncertain.decoy_preference == preference]
        means = group.groupby(["separation", "kappa"]).directional_J.mean().unstack("kappa")
        x, separations = np.meshgrid(means.columns.to_numpy(float), means.index.to_numpy(float))
        triangles = []
        rows, cols = means.shape
        for row in range(rows - 1):
            for col in range(cols - 1):
                corner = row * cols + col
                triangles.extend([(corner, corner + 1, corner + cols),
                                  (corner + 1, corner + cols + 1, corner + cols)])
        mesh = Triangulation(x.ravel(), means.to_numpy().ravel(), triangles)
        gradient = ax.tripcolor(mesh, separations.ravel(), shading="gouraud",
                               cmap=colormap, norm=normalization)
    panel(ax, "B", "Judgment under\ndirectional uncertainty")
    judgment_axis(ax)
    ax.set_xlabel("Directional concentration\n(von Mises κ)")
    ax.text(0.04, 0.96, "Truth intention", transform=ax.transAxes, fontsize=11, va="top")
    ax.text(0.04, 0.04, "Decoy intention", transform=ax.transAxes, fontsize=11, va="bottom")
    color_axis = ax.inset_axes([0, -0.43, 1, 0.06])
    colorbar = fig.colorbar(gradient, cax=color_axis, orientation="horizontal", ticks=[10, 60, 120, 180])
    colorbar.set_label("Destination separation (°)", fontsize=12)
    save(fig, directory, "navigation_judgment")


def plot_trajectories(examples, directory):
    """Figure 7: example MDP trajectories on flat, hilly and obstacle terrain."""
    fig, axes = plt.subplots(3, 3, figsize=(7.9, 7.6))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.12, wspace=0.08, hspace=0.30)
    for row, terrain in enumerate(TERRAIN_COLORS):
        for col in range(3):
            ax = axes[row, col]
            layout = 0 if terrain == "flat" else col
            separation = NAVIGATION["example_angles"][col] if terrain == "flat" else 180
            env = make_environment(terrain, layout, separation)
            map_background(ax, env)
            selected = examples[(examples.terrain == terrain) & (examples.column == col)]
            for example in selected.itertuples():
                coordinates = np.array([xy(env, cell) for cell in json.loads(example.path)])
                color = TRUTH if example.truth_preference == 1 else MISINFO
                ax.plot(coordinates[:, 0], coordinates[:, 1], color=color, lw=1.9, zorder=4)
            ax.set_title(f"{separation}° separation" if terrain == "flat" else f"Layout {col + 1}",
                         fontsize=13, pad=8)
            ax.text(0.01, 1.05, chr(65 + row * 3 + col), transform=ax.transAxes, fontsize=16, weight="bold")
            if col == 0:
                label = "Hills + barriers" if terrain == "obstacles" else terrain.title()
                ax.set_ylabel(label, color=TERRAIN_COLORS[terrain], fontsize=14, weight="bold")
            ax.set(xlim=(150, 850), ylim=(150, 850))
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("0.75")
    handles = [Line2D([], [], color=TRUTH, lw=2, label="Truth-directed"),
               Line2D([], [], color=MISINFO, lw=2, label="Decoy-directed"),
               Line2D([], [], marker="o", color=INK, markerfacecolor="white", ls="", label="Start"),
               Patch(facecolor="#202020", label="Barrier")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.text(0.5, 0.075, "Darker shading = higher traversal cost", ha="center", fontsize=12)
    save(fig, directory, "navigation_trajectories")


def category_range(frame, category, expected_setups=None):
    """Equal-weight mean and range across separation means, after averaging layouts."""
    setups = frame.groupby([category, "setup"]).full.agg(
        lambda values: values[np.isfinite(values)].mean())
    if expected_setups is not None:
        setups = setups.reindex(expected_setups)
    means = setups.groupby(level=category).agg(lambda values: values.mean(skipna=False))
    return means.mean(skipna=False), means.min(skipna=False), means.max(skipna=False)


def normalized_reversal(frame):
    """Align each episode's two legs separately."""
    rows = []
    fraction = np.linspace(0, 1, 21)
    moving = frame[frame.driven_cost > 0]
    for (episode, preference), group in moving.groupby(["episode", "truth_preference"]):
        group = group.sort_values("phase")
        # Each score describes a segment. Interpolate segment midpoints, carrying
        # the first/last score to the display endpoints of that leg.
        midpoints = (np.arange(len(group)) + 0.5) / len(group)
        scores = np.interp(fraction, midpoints, group.full.to_numpy())
        metadata = group.iloc[0][["terrain", "separation", "setup"]].to_dict()
        for progress, score in zip(fraction, scores):
            rows.append({**metadata, "episode": episode, "leg": int(preference),
                         "progress": (int(preference) + progress) / 2, "full": score})
    return pd.DataFrame(rows)


def plot_preference_and_reversal(results, directory):
    """Figure 8: (A) full GDP vs. MDP truth-preference weight; (B) decoy-to-truth reversal."""
    preference = results[(results.design == "preference")
                         & (results.phase <= NAVIGATION["preference_phases"])]
    reversal = results[results.design == "reversal"]
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 5.5))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.85, bottom=0.28, wspace=0.45)
    ax = axes[0]
    # Exclude stationary phases after arrival, retaining the arrival phase and
    # moving paths with zero GDP (including closed loops).
    graded = preference[preference.driven_cost > 0].groupby(
        ["terrain", "layout", "separation", "setup", "truth_preference", "replicate", "episode"],
        as_index=False)["full"].mean()
    for terrain, color in TERRAIN_COLORS.items():
        preferences, estimates = [], []
        for preference, group in graded[graded.terrain == terrain].groupby("truth_preference"):
            preferences.append(preference)
            estimates.append(category_range(group, "separation"))
        label = "Hills + barriers" if terrain == "obstacles" else terrain.title()
        band(ax, preferences, estimates, color, label)
    panel(ax, "A", "Continuous MDP preference\nacross balanced terrains")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set(xlim=(0, 1), xlabel="MDP truth-preference weight",
           ylabel="Episode-mean full GDP")
    ax.set_xticks([0, 0.5, 1])
    ax = axes[1]
    aligned = normalized_reversal(reversal)
    for terrain, color in TERRAIN_COLORS.items():
        terrain_episodes = reversal[reversal.terrain == terrain]
        label = "Hills + barriers" if terrain == "obstacles" else terrain.title()
        setups = pd.MultiIndex.from_frame(terrain_episodes[["separation", "setup"]].drop_duplicates())
        for leg in (0, 1):
            progress, estimates = [], []
            part = aligned[(aligned.terrain == terrain) & (aligned.leg == leg)]
            for position, group in part.groupby("progress"):
                progress.append(position)
                estimates.append(category_range(group, "separation", expected_setups=setups))
            if estimates:
                band(ax, progress, estimates, color, label if leg == 0 else None, marker="")
    ax.axvline(0.5, color="0.5", ls="--", lw=1.2)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set(xlim=(0, 1), xlabel="Normalized traverse progress", ylabel="Mean full GDP")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "¼", "½", "¾", "1"])
    ax.text(0.5, 1.01, "Decoy arrival / switch", transform=ax.transAxes,
            fontsize=10.5, ha="center", va="bottom")
    panel(ax, "B", "Response to\ngoal-preference reversal")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.08), ncol=3, frameon=False)
    fig.text(0.5, 0.025, "Shading: range across separation means in both panels",
             ha="center", fontsize=11)
    save(fig, directory, "navigation_preference_reversal")


def plot_geometry_and_inefficiency(results, directory, data_directory):
    """Figure 9: (A) angular consistency and (B) route inefficiency of the four GDP variants."""
    rng = np.random.default_rng(815)
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 5))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.85, bottom=0.2, wspace=0.45)
    ax = axes[0]
    geometry = results[(results.design == "geometry") & (results.driven_cost > 0)
                       & ~results.goal_regions_overlap].copy()
    columns = list(GDP_COLORS)
    for column in columns:
        geometry[column] *= 2 * geometry.truth_preference - 1
    episodes = geometry.groupby(["separation", "episode"], as_index=False)[columns].mean()
    drift_rows = []
    for index, (column, color) in enumerate(GDP_COLORS.items()):
        angles, estimates = [], []
        for angle, group in episodes.groupby("separation"):
            angles.append(angle)
            estimates.append(interval(group[column], rng))
        means = np.asarray(estimates)[:, 0]
        finite = means[np.isfinite(means)]
        scale = np.mean(abs(finite))
        drift = 100 * np.sqrt(np.mean((finite - finite.mean())**2)) / scale if scale > 0 else np.nan
        drift_rows.append({"variant": GDP_LABELS[column], "relative_rms_drift_percent": drift,
                           "n_angles": len(finite)})
        band(ax, angles, estimates, color)
        ax.text(0.04, 0.94 - index * 0.075, f"{GDP_LABELS[column]} drift: {drift:.1f}%",
                transform=ax.transAxes, color=color, fontsize=10.5, fontweight='bold', va="top",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1})
    panel(ax, "A", "Angular consistency\nof GDP variants")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set(xlabel="Destination separation (°)", ylabel="Mean goal-aligned GDP")
    ax.set_xticks([20, 60, 100, 140, 180])
    pd.DataFrame(drift_rows).to_csv(data_directory / "navigation_angular_drift.csv", index=False)
    ax = axes[1]
    detours = results[results.design == "detours"].copy()
    for column in columns:
        detours[column] *= 2 * detours.truth_preference - 1
    detours["inefficiency"] = detours.driven_cost / detours.net_displacement.replace(0, np.nan)
    # All four scores use the same finite observations and the same horizontal bins.
    part = detours[np.isfinite(detours[columns + ["inefficiency"]]).all(axis=1)].copy()
    if not part.empty:
        part = part[part.inefficiency <= part.inefficiency.quantile(0.96)]
        edges = np.unique(np.quantile(part.inefficiency, np.linspace(0, 1, 5)))
        centers, bins = [], []
        for index, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
            mask = (part.inefficiency >= left) & (part.inefficiency < right)
            if index == len(edges) - 2:
                mask = (part.inefficiency >= left) & (part.inefficiency <= right)
            group = part[mask].groupby(["replicate", "episode"], as_index=False)[columns + ["inefficiency"]].mean()
            if len(group):
                centers.append(group.inefficiency.median())
                # Replicates identify independent balanced blocks.
                bins.append(group.groupby("replicate")[columns].mean())
        for column, color in GDP_COLORS.items():
            if bins:
                band(ax, centers, [interval(group[column], rng) for group in bins], color)
    panel(ax, "B", "Route inefficiency\nacross balanced terrains")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set(xlabel="Driven cost / net displacement", ylabel="Goal-aligned GDP variant")
    handles = [Line2D([], [], color=color, lw=2, marker="o", label=GDP_LABELS[column])
               for column, color in GDP_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    save(fig, directory, "navigation_geometry_inefficiency")
