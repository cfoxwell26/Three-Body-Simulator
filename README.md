# Chaotic Three-Body Orbital Simulator

A small, fun demo that numerically simulates the classic **Pythagorean
three-body problem** — three point masses under mutual Newtonian gravity,
famous for producing wildly chaotic motion from simple, deterministic rules —
and renders the result as an **interactive 3D Plotly animation** (a standalone
HTML file you can open in any browser, rotate, zoom, and scrub through time).

## Why the Pythagorean three-body problem?

In 1913, Burrau posed a deceptively simple setup: three masses (3, 4, and 5
units) placed at rest on the vertices of a 3-4-5 right triangle. There's no
closed-form solution to the general three-body problem, and this particular
configuration is a well-known example of **sensitive dependence on initial
conditions** — tiny numerical differences compound into dramatically different
trajectories, including close encounters and near-ejections. It's a great
visual demonstration of chaos in a deterministic system.

## Project structure

```
three-body-simulator/
├── environment.yml     # conda environment definition (three-body-sim)
├── requirements.txt     # pip fallback / reference
├── physics.py            # equations of motion + solve_ivp integration
├── visualize.py           # builds the animated 3D Plotly figure
└── main.py                 # CLI entry point: physics -> visualize -> HTML
```

## Setup

Create and activate the conda environment:

```bash
conda env create -f environment.yml
conda activate three-body-sim
```

(Alternatively, `pip install -r requirements.txt` into an existing Python 3.13
environment.)

## Running

Default run (Pythagorean scenario, dark theme, trails on):

```bash
python main.py
```

This prints the output HTML path plus start/end total energy (a rough sanity
check — chaotic 3-body systems don't conserve energy perfectly under numerical
integration, but it shouldn't drift wildly).

Other examples:

```bash
# Random scenario with a specific seed
python main.py --scenario random --seed 1

# Light theme
python main.py --theme light

# Disable motion trails
python main.py --no-trail

# Custom duration/frames/output path
python main.py --duration 100 --frames 500 --output my_run.html
```

### CLI options

| Flag | Default | Description |
| --- | --- | --- |
| `--scenario` | `pythagorean` | `pythagorean` or `random` initial conditions |
| `--seed` | `0` | Random seed (only used with `--scenario random`) |
| `--duration` | `70` | Simulated time units to integrate over |
| `--frames` | `300` | Number of animation frames to resample onto |
| `--output` | `three_body.html` | Output HTML file path |
| `--theme` | `dark` | `dark` or `light` Plotly theme |
| `--no-trail` | off | Disable motion trails |

## Viewing the result

`main.py` writes a standalone HTML file (default `three_body.html`) into the
project folder. Open it in any browser:

```bash
open three_body.html   # macOS
```

In the browser you can:

- Hit **Play** to animate the three bodies, or drag the **slider** to scrub
  through time.
- **Rotate/zoom/pan** the 3D scene by dragging and scrolling.
- Watch each body's **trail** (colored, semi-transparent line) grow over time,
  showing the path traced so far.
