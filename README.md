# MMRS Simulator

<p align="center">
  <strong>Multi-Mobile Robot System Simulator for Deadlock Avoidance Research</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13+-blue.svg" alt="Python"/>
  <img src="https://img.shields.io/badge/Framework-PyQt5-green.svg" alt="PyQt5"/>
  <img src="https://img.shields.io/badge/License-Academic-orange.svg" alt="License"/>
  <img src="https://img.shields.io/badge/Status-In%20Development-yellow.svg" alt="Status"/>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#key-features">Features</a> •
  <a href="#installation">Installation</a> •
  <a href="#usage">Usage</a> •
  <a href="#configuration">Configuration</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#benchmark-and-tests">Benchmark</a>
</p>

---

## Overview

**MMRS Simulator** is a research-oriented simulation platform developed as part of a Master's thesis at [Wrocław University of Science and Technology](https://pwr.edu.pl/en/). The application provides a comprehensive environment for simulating **Multi-Mobile Robot Systems (MMRS)** with focus on:

- **Deadlock Avoidance** — a supervisor driven by a Petri net of the system, granting shared
  zones only when the resulting state is safe (banker's check)
- **Dynamic Route Reconfiguration** — detours around occupied zones inserted into the net at
  run time as one checked transaction
- **Trajectory Generation** — smooth paths built from quadratic Bézier curves
- **Performance Analysis** — real-time metrics in the GUI and a headless benchmark of all
  scenarios and control methods

## Key Features

### Collision Sector Detection

The simulator detects the stretches of the paths where two robots could collide and turns each of them into a shared resource that only one robot may hold at a time.

### Real-Time Statistics

Monitor individual robot performance and system-wide metrics during simulation execution. Times are
simulated seconds, so they do not depend on the playback speed.

### Path creation

A robot's path is built automatically from its marked points as a chain of quadratic Bézier curves.

### Feature Summary

| Feature | Description |
|---------|-------------|
| **Path Planning** | Automatic path generation using quadratic Bézier curves |
| **Collision Detection** | Collision sectors of every pair of robot paths, used as shared resources |
| **Petri Net Model** | MMRS net with one place per resource and a stage lattice per robot |
| **Deadlock Avoidance** | First come, first served grants filtered by a banker's check on the net marking |
| **Convoys** | Stretches two robots drive the same way are cut into cells, so one follows the other along them |
| **Feasibility Check** | Each scenario is classified as feasible, infeasible or invalid before the run |
| **Dynamic Bypass** | Detours around blocked zones, committed only when the new net state is safe |
| **Performance Metrics** | Individual and system completion time measurement |
| **Visual Debugging** | Paths, control points, sectors, detours and a live view of the net marking |
| **Benchmark** | Headless runs of every scenario and control method with result comparison |
| **YAML Configuration** | Flexible robot configuration for easy scenario setup |

## Installation

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (dependency management)

### Quick Start

```bash
git clone https://github.com/Mastej-Git/mmrs-sim.git
cd mmrs-sim

uv sync
make run
```

### Make Targets

| Target | Command |
|--------|---------|
| `make run` | Start the GUI |
| `make test` | Run the unit tests |
| `make benchmark` | Run the benchmark and compare it with `benchmark_results/baseline.json` |
| `make ruff_check` | Lint the code |

## Usage

### Simulation Workflow

```
1. Choose method  →  2. Load AGVs  →  3. Run Simulation  →  4. Analyze Results
   (control panel)     (YAML config)     (Real-time view)      (Statistics tab)
```

The sector layout and the Petri net are built when a scenario is loaded, so the control
method has to be chosen before loading.

### Control Methods

| Method | Description |
|--------|-------------|
| **Default** | Petri net supervisor: robots request the shared zones ahead of them and wait for a safe grant |
| **Dynamic** | Default supervision with detours around zones held by other robots, when waiting would take longer |
| **No Collision** | No coordination; robots drive their paths freely (lower bound of the completion time) |

Scenarios whose paths start or end inside a collision sector are reported as invalid and
are not run by the supervisor.

### Controls

| Button | Action |
|--------|--------|
| **Run** | Start/resume simulation |
| **Pause** | Pause simulation and timing |
| **Reset** | Reset robots to initial positions (detours are removed) |
| **Playback Speed** | Simulated seconds per real second (×1, ×2, ×5, ×10); results do not depend on it |

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Space` | Start/Stop simulation |
| `→` | One simulation step (0.05 s), regardless of the playback speed |
| `R` | Full reset |
| `Q` | Quit application |

### Supervisor Debug Panel

The panel on the left shows the state of the net supervisor while the simulation runs:

- **Petri net** — feasibility verdict, net size, free resources, the queue of pending
  requests, requests refused by the banker's check, bypass statistics and whether the
  P-invariants hold;
- **per robot** — status, speed, position on the path, the stage place marked in the net,
  held and requested resources, and the permitted horizon.

**Print All Info** prints the full marking, the acquisitions and releases on every route
and the sector layout to the console.

## Configuration

### Visualization Options

| Option | Description |
|--------|-------------|
| **Show Paths** | Display Bézier curve trajectories |
| **Show Mid Points** | Display control points of Bézier curves |
| **Show Lines** | Display connection lines between control points |
| **Show Coll Sectors** | Highlight collision sectors on paths |

### Robot Definition (YAML)

Coordinates are in metres. Each robot refers to a profile in `robot_profiles/`, which holds its
physical limits and the tracking tolerance δ of the motion controller.

```yaml
agvs:
  - id: agv0
    marked_states:
      - [1.02, 5.1]
      - [7.48, 5.1]
    profile: turtlebot4
    color: "#12700EFF"
    path_color: "#17D220"

  - id: agv1
    marked_states:
      - [6.8, 6.8]
      - [2.38, 1.7]
    profile: turtlebot4
    color: "#330DCEFF"
    path_color: "#2F75CB"
```

### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `id` | string | Unique robot identifier |
| `marked_states` | list | Waypoints `[x, y]` to visit (m) |
| `profile` | string | Robot profile, a file name in `robot_profiles/` |
| `color` | string | Robot color (hex RGBA) |
| `path_color` | string | Path color (hex) |
| `path` | list | Optional quadratic Bézier curves `[[x, y], [x, y], [x, y]]` of the path; built from the marked states when missing |
| `start_offset` | map | Optional start off the path: `lateral` distance to its left (m) and `heading` relative to it (rad, below π/2) |

Without `path`, the path leaves the start towards the next marked state. The robot starts on its
path facing along it, unless `start_offset` moves it.

### Robot Profile (`robot_profiles/turtlebot4.yaml`)

| Parameter | Description |
|-----------|-------------|
| `radius` | Body radius (m) |
| `wheel_separation`, `wheel_radius` | Differential-drive geometry (m) |
| `max_wheel_speed`, `max_angular_speed`, `max_acceleration` | Actuator limits (m/s, rad/s, m/s²) |
| `tracking_tolerance` | δ, the largest deviation of the robot from its path (m) |
| `reference_tolerance` | Part of δ the tracking reference may deviate from the path (m) |
| `localization_tolerance` | Part of δ the pose estimate of the robot may deviate from its true pose (m, default 0) |
| `reference_ratio` | Share of the limits the reference profile may use, below 1; the rest is left to feedback |
| `safety_margin` | m, the gap the robot keeps to others even when both reach the edges of their tubes (m, default 0) |

The rest of δ, δ − `reference_tolerance` − `localization_tolerance`, is the controller tolerance,
the largest distance of the pose estimate from the reference the controller has to keep. The
TurtleBot 4 profile has δ = 0.08 = 0.03 + 0.02 + 0.03 m, the localization part assuming an error of
about 1 cm per coordinate. Two robots conflict where their path points are closer than
`r_i + δ_i + m_i + r_j + δ_j + m_j`, so robots within their tubes keep at least `m_i + m_j` between
their bodies; the reference
wheel speed, angular speed and wheel acceleration are `reference_ratio` times the actuator limits.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        GUI Layer                            │
│              PyQt5 + Matplotlib Visualization               │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│           Supervisor (DES Layer, StageTransitionControl)    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │ Path Creation│  │  Collision   │  │     MMRSNet      │   │
│  │   (Bézier)   │─▶│   Sector     │─▶│   (Petri net,    │   │
│  │              │  │  Detection   │  │   feasibility)   │   │
│  └──────────────┘  └──────────────┘  └──────────────────┘   │
│  ┌──────────────────────────┐  ┌────────────────────────┐   │
│  │      NetSupervisor       │  │      RouteBypass       │   │
│  │ (grants, banker's check, │◀─│ (detours as net        │   │
│  │  horizons)               │  │  transactions)         │   │
│  └──────────────────────────┘  └────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ TubeMonitor (robots out of their tubes creep back,   │   │
│  │ the others keep away from them)                      │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   Robot Control Layer                       │
│   StagePassControl (plan along the reference up to the      │
│   horizon) + RobotMotionControl (Samson path following)     │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    AGV (Robot Model)                        │
│        DifferentialDrive (kinematic plant, wheel limits)    │
│        PoseEstimate (localization error)                    │
└─────────────────────────────────────────────────────────────┘
```

## Theoretical Background

The [maneuver-reservation paper and reproducible experiments](docs/maneuver-reservations/README.md) compare whole-bypass and incremental permissions on crossing and parallel routes.

### Path Generation

Trajectories are generated using **quadratic Bézier curves**:

$$B(t) = (1-t)^2 P_0 + 2(1-t)t P_1 + t^2 P_2, \quad t \in [0, 1]$$

### Collision Sectors

For every pair of curves of two robots the parameter pairs $(t_1, t_2)$ at which the robot
discs would overlap are found and clustered. Each cluster is a **resource** of capacity one,
and its projections on the two paths are the **collision sectors**. Sectors close to each other
on one path are merged; the remaining stretches are private. Robots have to start and end
in private stretches.

A cluster the two robots drive the same way, their headings in it differing by less than 80° on
average, runs along $s_1 = s_2$ in the arc lengths of the curves. It is cut across into **convoy
cells** 0.24 m long along $(s_1 + s_2)/2$, each a resource of its own (ids ending in `_c<n>`), and
every conflict of the cluster lies in one of them. Both robots pass the cells in the same order,
so a robot follows another one along a shared stretch a few cells behind, about the sum of their
safety radii, a cell and its braking distance (0.77 m for two TurtleBot 4), instead of waiting until
the other has left the stretch. Head-on stretches and crossings at right angles stay whole;
`StageTransitionControl.convoy = False` keeps every cluster whole.

### Tracking Reference

The planned path has curvature jumps between its curves, so the robot tracks a smooth reference
kept in a tube around it. The path
is sampled every $h = 1$ cm ($p_i$) and the reference points $x_i$ solve the convex problem

$$\min_x \sum_i \lVert x_{i-1} - 2x_i + x_{i+1} \rVert^2 + w \sum_i \lVert x_i - p_i \rVert^2
\quad \text{s.t.} \quad \lVert x_i - p_i \rVert \le r_i, \qquad w = (h / \ell)^4$$

by ADMM, with smoothing length $\ell = 0.1$ m, and are joined by a cubic spline. The tube radius
$r_i$ is `reference_tolerance`, and 1 cm at the marked states, which the robot should pass as
closely as possible; the start pose and the end are kept. The controller keeps the pose estimate
of the robot within the controller tolerance of the reference and the estimate is within
`localization_tolerance` of the robot, so the robot stays within δ of its path, along it as well as
across it, and the collision sectors hold. A corner of a hand-drawn path that cannot be rounded
inside the tube to a radius of at least twice the controller tolerance becomes a stop, where the
robot turns in place.
The samples map the arc length of the reference to that of the path, in which the supervisor
works: the arc length of the robot is the one of its closest reference point, and its position on
the path is the path point matching it.

### Speed Profile

At speed $v$ on a reference of curvature $\kappa$, a wheel at $b/2$ from the centre moves at
$v(1 \pm \tfrac{b}{2}\kappa)$ and accelerates at $a(1 \pm \tfrac{b}{2}\kappa) \pm \tfrac{b}{2}\kappa' v^2$.
With $u = v^2$ and the acceleration $a = \tfrac{1}{2}\,du/ds$ constant between the reference
samples, the limits

$$\left|v\left(1 \pm \tfrac{b}{2}\kappa\right)\right| \le v_w, \qquad |v\kappa| \le \omega_{max}, \qquad
\left|a\left(1 \pm \tfrac{b}{2}\kappa\right) \pm \tfrac{b}{2}\kappa' u\right| \le a_w$$

(the reference values of the profile) are linear in $(u, a)$ at every sample. The largest $u$ from
which the robot can still keep them and stop where it has to — at the end, at the stops of the
reference and at its horizon — is computed backwards over the samples, as the controllable sets
of TOPP-RA (Pham & Pham, 2018). The plan of the robot accelerates as hard as the limits let it
without exceeding it, so it slows down before tight curves and comes to rest exactly at the
horizon, which is mapped from the path onto the reference. At a stop it turns in place as fast as
the wheels allow.

### Motion Control

The robot is a kinematic differential drive: over each step it drives along the circular arc of
the commanded speeds as far as its actuators allow — each wheel within `max_wheel_speed` and
changing its speed at most at `max_acceleration`, the turn rate within `max_angular_speed`.
Relative to its closest reference point, with curvature $\kappa$, the robot is $d$ to the left of
the reference and its heading differs by $e$. It follows the reference with Samson's path
following law (Samson, 1995):

$$v = \frac{p\,(1 - \kappa d)}{\cos e}, \qquad
\omega = v\left(\frac{\kappa \cos e}{1 - \kappa d} - k_2\, d\, \frac{\sin e}{e} - k_3\, \mathrm{sgn}(v)\, e\right),
\qquad k_2 = \frac{1}{L^2},\ k_3 = \frac{2}{L}$$

so the closest point moves at the speed $p$ along the reference, $d^2/2 + e^2/(2k_2)$ never grows
and small errors decay critically damped over the distance $L = 0.1$ m. The law depends on the
path, not on time: where the wheels cannot follow, the robot slows down along the same curvature.
$p$ is the speed of the plan, plus what makes up the lag $\Delta$ of the robot behind it within one
step, or at most $\sqrt{2 a_f \Delta}$, with $a_f$ the acceleration the plan leaves to feedback, so
the robot catches up without passing the plan and the horizon.

The controllers, the supervisor and the tube monitor know the robot only by its pose estimate, its
true pose plus an error: by default none, or a Gauss–Markov process with standard deviations of the
position coordinates and the heading and a correlation time (`LocalizationNoise`), its position part
clipped to `localization_tolerance`. The speeds come from the wheels, without error. The robot has
finished when its estimate is within the controller tolerance of the end. The benchmark measures
collisions and clearances by the true poses, the largest distance of the robots from the reference
and path points they take themselves to be at also by the true poses, and how far they passed a
horizon by their estimates.

### Tube Monitor

The collision sectors keep two robots apart only while both stay within δ of their paths. In the
coordinated methods `TubeMonitor` checks that every step by the pose estimates. A robot whose
estimate is further than δ − `localization_tolerance` from its path is out of its tube until its
estimate is back within that of its path and within the controller tolerance of its reference. Meanwhile its
plan creeps at a fifth of the reference speed, braking down to it within the reference limits; the
controller brings it back over the same distance as at full speed. Wherever one of two robots is
out of its tube, neither moves to a point of its path where it could come closer to the other's
body than $m_i + m_j$, nor closer than it already is; the other's body is taken within its
localization tolerance of its estimate. Its horizon is pulled back before the first
such point, or to where it can stop. A robot in its tube is taken to stay within δ of its path, one
out of it within its current distance. If the stray robot cannot get back to its path without
passing too close to another, both stand still: a rare violation ends in a standstill, not in a
collision.

### MMRS Petri Net

The system is modelled by an S³PR-like Petri net:

- one place per resource, marked while the resource is free;
- per robot, a lattice of **stage places** $a_i r_j$: the robot has done $i$ acquisitions and
  $j$ releases and holds the corresponding resources;
- **acquisition** transitions (controllable) take the tokens of a group of sectors,
  requested a braking distance before its entry; a sector joins the group that still holds a
  resource other than a convoy cell where the sector starts, so convoy cells are entered one by one;
- **release** transitions (uncontrollable) return a resource when the robot passes the
  end of the last original sector using it (gradual release); a release at the entry of a later
  group follows its acquisition, as a robot standing at the entry is still in the sector ending there.

The P-invariants — every resource plus the stages holding it carry one token, every robot
has one stage token — encode mutual exclusion and are checked in the debug panel.

### Supervision

In every cycle the supervisor fires the releases the robots have passed, queues the
requests of robots that reached their request points and grants them first come, first
served when the acquisition is enabled and the marking after firing is **safe**: by a
banker's check there is an order in which the robots can drive to their ends one at a time.
A waiting robot holds nothing but convoy cells, and each robot may move up to its **horizon** — the
entry of its next ungranted group — where its speed profile lets it stop.

Before the run the net is classified as **feasible** (a safe order exists), **infeasible**
(no robot can finish) or **invalid** (a path starts or ends inside a collision sector).

### Dynamic Bypass

With the Dynamic method a robot holding nothing that approaches a zone it would not be granted
now may leave its path for a detour around the zone: a quadratic B-spline offset to either side
(turns up to 75°) that rejoins the path past the zone. The detour leaves the path at least 0.5 m past
the point where the robot can stop from its current speed, so it can brake to a stop before its
reference changes. It skips no marked state: it leaves after the last one before the zone and
rejoins the path by the next one, and a zone containing a marked state is not bypassed. It is
tried while the ramp onto the offset is at most 1.5 offsets long, again whenever the net marking
changes, and only if the robot would otherwise wait longer than the detour takes in addition. The zone
is the group and the convoy cells overlapping it in turn. The sectors of the robots it concerns and the net are rebuilt, and
every robot is mapped to a stage of the new net by its position. The tracking reference is
smoothed again only from 0.5 m before to 0.5 m after the detour, pinned to the old one outside.
The new net is committed only if no resource is held twice, no granted permission is revoked,
the marking is safe, the robot can continue along the detour and its new reference has no stop
and no radius below twice the controller tolerance; otherwise nothing changes.

## Scenarios

The benchmark scenarios in `scenarios/` are written by `scenarios/build.py` (`make scenarios`), so
change the generator rather than the files. Each scenario isolates one effect and each series varies
one parameter; the paths are drawn exactly from straight lines, circular arcs and corners. The
earlier hand-made scenes are kept in `agvs_desc/sketches/`.

| Family | Robots | Isolates | Series |
|--------|--------|----------|--------|
| `motion` | 1 | Speed plan and tracking controller | Straight line; semicircles of radius 0.25–2 m; slaloms; corners of 30–180°, the sharp ones with a stop and a turn in place; starts off the path |
| `pairs` | 2 | Granting of a single conflict | Crossings at 90–15°; later arrival at a right-angle crossing; a shared stretch driven head-on or in one direction; parallel lines 0.02 m closer and further than the sum of the safety radii |
| `deadlock` | 2–8 | Cyclic conflicts that greedy granting would lock | Pinwheels of 3, 5 and 8 lines around the centre; crossroads driven straight and turning left; a corridor with a passing bay, met at the bay and away from it |
| `convoy` | 2–4 | Following along a shared lane | 2, 3 and 4 robots joining a 3 m lane at once 1 m apart along it; 3 robots 0.6 and 0.8 m apart |
| `bypass` | 2–4 | Detours of DYNAMIC | A zone held long enough for a detour to pay; the same with the detour blocked by parked robots and by an oncoming one; a crossing where the wait is shorter than any detour |
| `warehouse` | 4–12 | Target application | Deliveries from shelf bays to workstation bays and pickups back on a one-way loop of lanes, three random task sets per fleet size |
| `random` | 2–16 | Statistics | Five layouts of `generate_scenario.py` per series: 2–8 robots in a 9.5 m square, and 4 to 16 robots at the density of 8 in 9.5 m |

The `meta` section of a scenario gives its family, description, parameters and expected results:

```yaml
meta:
  family: pairs
  description: Two straight lines crossing at their middles, ...
  parameters: {angle: 90}
  expect:
    all: {outcome: finished, max_path_error: [null, 0.08]}
    DEFAULT: {collisions: 0, wait_time: [0.05, null]}
    DYNAMIC: {collisions: 0, wait_time: [0.05, null]}
    NO_COLLISION: {collisions: [1, null]}
```

An expectation names a result of the benchmark and gives its value or a range `[low, high]`, `null`
leaving a side open; `all` applies to every control method. The expectations of NO_COLLISION show
that the conflict is real. Building the random family takes most of a minute;
`uv run python3.13 -m scenarios.build --families motion pairs` builds only some families.

## Benchmark and Tests

```bash
make test                                   # unit tests
make benchmark                              # scenarios/ × all methods, compared with the baseline
uv run python3.13 benchmark.py --modes DEFAULT DYNAMIC agvs_desc/sketches/six_circles.yaml
uv run python3.13 benchmark.py --block-release --block-acquisition   # whole merged blocks
uv run python3.13 benchmark.py --no-convoy                           # shared stretches entered whole
```

`benchmark.py` runs each scenario without the GUI and reports makespan, flowtime, waiting
time, collisions, held resources, safety denials, bypass statistics and tracking errors. It also measures

| Result | Meaning |
|--------|---------|
| `makespan_ratio`, `flowtime_ratio` | Makespan and flowtime relative to the robots driving alone, i.e. to the finish times of NO_COLLISION |
| `min_clearance` | Smallest gap between the bodies of two robots, negative when they overlap (m) |
| `max_path_error`, `rms_path_error` | Largest and root mean square distance of the robots from their paths (m) |
| `restarts` | How many times a robot set off again after standing, including turns in place |
| `tube_exits` | How many times a robot left its tube in a coordinated method |
| `step_time_us` | Computing time of a step per robot (µs), not deterministic |

and summarises them per family. It lists the runs that miss an expectation of their scenario and then
exits with status 1. Results are written to `benchmark_results/latest.json`; `--compare FILE` lists the
runs that got better or worse. Runs are deterministic. `benchmark_results/baseline.json` holds the
results of the current suite.

The [Lean 4 verification package](verification/lean/README.md) checks the current fixed-net invariants and swept motion permissions from two control events in an explicit synthetic regression scene. The scene uses the current controller and profile API; it is separate from the scaled TurtleBot 4 demonstration.

## Project Structure

```
mmrs-simulator/
├── main.py                      # Entry point
├── GUI.py                       # Main window (layout, wiring, theme)
├── benchmark.py                 # Headless benchmark of all scenarios
├── generate_scenario.py         # Random valid scenario generator
├── uml_model.py                 # Class diagram (rendered by the public PlantUML server)
├── control/
│   ├── AGV.py                   # Robot model
│   ├── RobotProfile.py          # Robot type: dimensions, limits, tracking tolerance
│   ├── RobotState.py            # State management
│   ├── RobotMotionControl.py    # Samson path following of the reference
│   ├── DifferentialDrive.py     # Kinematic differential-drive plant with wheel limits
│   ├── PoseEstimate.py          # Pose estimate with a bounded Gauss–Markov localization error
│   ├── StagePassControl.py      # Plan along the reference up to the horizon
│   ├── SpeedProfile.py          # Time-optimal speed profile along the reference (TOPP-RA)
│   ├── StageTransitionControl.py # Supervisor: layout, net, simulation step
│   ├── Bezier.py                # Bézier curves of any degree (points, split, bounds, curvature)
│   ├── PathGenerator.py         # Bézier paths
│   ├── PathCoordinate.py        # Arc-length coordinate along a path
│   ├── TubeReference.py         # Smooth reference within a tube around the path
│   ├── CollisionSectorDetector.py # Conflict clusters of curve pairs, convoy cells
│   ├── MMRSNet.py               # Petri net of the system, feasibility check
│   ├── NetSupervisor.py         # Grants, banker's check, horizons
│   ├── RouteBypass.py           # Dynamic detours as net transactions
│   ├── TubeMonitor.py           # Robots out of their tubes creep back, the others keep away
│   ├── RandomMarkedStatesGenerator.py
│   └── petri_nets/              # Generic Petri net (places, transitions, markings)
├── qt_widgets/
│   ├── ControlPanel.py          # Right-hand control panel
│   ├── DebugPanel.py            # Supervisor debug panel (net marking)
│   ├── SimulationTab.py         # Toolbar + visualization
│   ├── StatisticsTab.py         # System and robot times
│   ├── ShowElementsController.py # "Show elements" buttons
│   ├── ScenarioLoader.py        # Loading AGVs (and maps)
│   └── Visualizer.py            # Visualization
├── utils/
│   ├── YamlAGVLoader.py
│   ├── MapLoader.py
│   ├── StyleSheetLight.py
│   └── StyleSheetDark.py
├── tests/                       # Unit tests
├── scenarios/                   # Benchmark scenarios by family, written by scenarios/build.py
├── agvs_desc/sketches/          # Earlier hand-made scenarios
├── robot_profiles/              # Robot types referenced by the scenarios
├── maps/                        # Occupancy maps
├── benchmark_results/           # Benchmark baseline
└── docs/                        # Notes on the refactoring
```

## Development

| Tool | Purpose |
|------|---------|
| [uv](https://docs.astral.sh/uv/) | Dependency management |
| [Ruff](https://docs.astral.sh/ruff/) | Linting & formatting |
| [PyQt5](https://pypi.org/project/PyQt5/) | GUI framework |
| [Matplotlib](https://matplotlib.org/) | Visualization |

## Roadmap

- [x] Petri net-based DES abstraction
- [x] Dynamic path replanning
- [ ] Multi-objective optimization
- [ ] ROS 2 integration
- [ ] Extended algorithm comparison

## Author

**Michał Mastej**

Master's Thesis — Wrocław University of Science and Technology  
Faculty of Electronics, Photonics and Microsystems  
Control Engineering and Robotics

## License

This project is developed for academic purposes as part of a Master's thesis.
