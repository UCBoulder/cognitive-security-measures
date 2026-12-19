# Repository Info
Synthetic betting and navigation analyses for "*Measuring Cognitive Security: Translating Theory to Empirical Investigation*".

Authors: Erin E. Richardson, Allison P. A. Hayman, Leanne M. Hirshfield, Aaron R. Allred

Date: December 8, 2026

## Run
Use Python 3.11 or newer. 
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```
CSV data and PNG figures are written to `outputs/data/` and `outputs/figures/`.
The full run generates all paper simulations and independently scores their paths
with RRT*. It can take substantial time.

## Code Outline
| File | Contents                                                                         |
| --- |----------------------------------------------------------------------------------|
| `settings.py` | Seeds, sample sizes, terrain designs and planner parameters.                     |
| `simulation.py` | Synthetic probability reports, headings and MDP trajectories.                    |
| `terrain.py` | Maps, barriers, destination regions and stratified placements.                   |
| `planning.py` | Dijkstra grid costs for generation; separate RRT* costs for scoring.             |
| `measures.py` | Betting and circular judgment scores; four GDP variants.                         |
| `run.py` | Experiment conditions, separate observation/latent/score tables and entry point. |
| `figures.py` | Paper plots, appendix, and figure style settings.                                | |


## Simulation design

- **Betting:** analytical curves for four reference pairs and matched absolute
  errors. The report-noise analysis uses 400 Gaussian errors (SD 6 percentage
  points), shared across target probabilities and reference gaps of 10, 30, and 
  60 percentage points. Reports are clipped to [0, 1] before scoring.
- **Navigation judgment:** exact circular-distance-ratio curves at 25%, 50%, 75%
  and 100% certainty. Separate von Mises reports vary concentration and separation
  at 100% certainty. 
- **Graded MDP preference:** 30 layouts × 3 terrains × 4 separations
  (30°, 60°, 120°, 180°) × 50 episodes = 18,000 episodes per weight, repeated
  at 11 truth-preference weights. Each trajectory lasts up to six phases of
  12 movements. Endpoint weights stop at the selected destination; intermediate
  weights stop at either destination. Episode means exclude stationary phases.
- **Preference reversal:** the same 360 conditions and 50 episodes per condition.
  Generate separate trajectories, first targeting decoy until arrival, then truth
  until arrival. Matching condition/repetition indices share movement random draws
  with the fixed-weight analysis. Each leg occupies half the display axis.
  Phase-midpoint scores are interpolated to 21 positions per leg separately.
- **Angular consistency:** flat terrain, 300 episodes per generating destination
  per separation (21°–171° in 10° steps, plus 180°). Decoy-directed scores are sign-reversed
  for goal alignment. Episode means exclude stationary phases (zero driven cost).
- **Route inefficiency:** a separate set of 3 designed layouts × 3 terrains ×
  4 separations (10°, 60°, 120°, 180°) × 500 episodes = 18,000 episodes.
  Each condition has 125 episodes for each destination/temperature combination:
  truth or decoy, with base temperature 13 or 26. Each episode has eight phase
  windows, with movement stopping at the selected goal. Phases with zero net 
  displacement are excludedAll variants use the same finite observations, a pooled
  96th-percentile cutoff and four quantile bins of driven cost/net displacement. 
  This ratio combines terrain cost and tortuosity.

Figure 8 uses 30 fixed placement layouts, each with two Gaussian hills and two
separately sampled gapped barriers. Hilly maps omit barriers; flat maps omit both.
Flat layout labels repeat one physical terrain with separate movement draws.
Hill and barrier centers each visit all 30 strata of a start-centered disk
(radius 350 pixels; 5 equal-area rings × 6 sectors). Each barrier orientation
visits all 30 equal bins over 0–180°. Feasibility resampling stays in the assigned
strata and preserves start/goal clearance and reachability. The paper's appendix 
displays this entire bank.

The MDP linearly weights truth and decoy grid cost-to-go fields, adds immediate
movement cost and applies Boltzmann sampling. Temperature is multiplied by local
terrain cost density. The scoring planner is a separate, continuous RRT* tree.

## Scores and summaries

Navigation judgment uses shortest angle to truth and decoy references, scaled by
certainty/100. Betting uses absolute probability distances in the same ratio.

Raw GDP is differential truth-versus-decoy cost-to-go reduction divided by twice the
driven cost. Angle-adjusted GDP additionally divides by the sine of half the
local destination-bearing separation, measured from segment start. Evidence-weighted
GDP multiplies raw GDP by net displacement/reference length. Full GDP includes
both adjustments. The reference length is fixed at half the trial-start-to-truth
center distance. The evidence weight is linear and uncapped.

Figure 8 gives equal weight to layouts within each separation, then to the four
separations within each terrain. Bands span the minimum and maximum separation
means. Figure 9 uses 400 percentile-bootstrap resamples: episode means for angular
consistency, and repetition means for route inefficiency. For the latter, each
repetition contains one episode per condition, with one goal/temperature setting;
phase scores are averaged within episode/bin, then across conditions within the
repetition. Relative RMS angular drift summarizes variation across separation means.

## Outputs

All figures are written to `outputs/figures/`:

| Paper figure | PNG | Content |
| --- | --- | --- |
| Fig. 2 | `betting_reference_pairs.png` | Judgment versus reported probability. |
| Fig. 3 | `betting_matched_error.png` | Equal absolute errors with different judgment scores. |
| Fig. 4 | `betting_reference_separation.png` | Reference distributions and fixed-noise report scores. |
| Fig. 5 | `navigation_paradigm.png` | Navigation paradigm illustration. |
| Fig. 6 | `navigation_judgment.png` | Reported heading curves and directional-uncertainty gradient. |
| Fig. 7 | `navigation_trajectories.png` | Predetermined example paths across terrain designs. |
| Fig. 8 | `navigation_preference_reversal.png` | Graded preference and arrival-triggered reversal. |
| Fig. 9 | `navigation_geometry_inefficiency.png` | Four GDP variants across geometry and route cost. |
| Supplement | `navigation_layouts_appendix.png` | All 30 placement layouts. |

All data files are written to `outputs/data/`:

| Data file | Contents |
| --- | --- |
| `betting_reports.csv` | Simulated reports with shared reporting errors. |
| `betting_matched_error.csv`, `betting_separation_curves.csv` | Values plotted in Figs. 3 and 4. |
| `navigation_judgment_{observations,latent,scores}.csv` | Reported headings, intended headings and directional J (join on `observation`). |
| `navigation_path_{observations,latent,scores}.csv` | Phase paths, generating preferences and GDP scores (join on `episode`, `phase`). |
| `navigation_example_paths.csv` | Paths displayed in Fig. 7, chosen before scoring. |
| `navigation_angular_drift.csv` | Relative RMS angular drift per GDP variant (Fig. 9A). |
| `navigation_layout_placements.csv` | Hill and barrier placements for the 30 layouts. |

Observation tables hold only what the scorers see (reports or phase paths), latent tables hold the
generating intentions and policy settings, and score tables hold the resulting measures.
Latent columns are joined to scores only when figures are drawn.

Generated outputs and local environments are excluded from Git by `.gitignore`.
