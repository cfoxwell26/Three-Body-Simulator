"""Physics engine for the chaotic three-body simulator.

Models three point masses under mutual Newtonian gravity in 3D. State for each
body is stored as a 6-element block ``[x, y, z, vx, vy, vz]``, giving an
18-element state vector for the full 3-body system.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

N_BODIES = 3
STATE_SIZE_PER_BODY = 6


def derivatives(t: float, state: np.ndarray, masses: np.ndarray, G: float = 1.0, eps: float = 1e-3) -> np.ndarray:
    """Compute d(state)/dt for the 3-body system.

    ``state`` is flattened as 3 blocks of ``[x, y, z, vx, vy, vz]``. Returns the
    derivative in the same layout: ``[vx, vy, vz, ax, ay, az]`` per body.

    A softening factor ``eps`` is added to the squared distance in the
    denominator to avoid singularities during close encounters.
    """
    bodies = state.reshape(N_BODIES, STATE_SIZE_PER_BODY)
    positions = bodies[:, :3]
    velocities = bodies[:, 3:6]

    accelerations = np.zeros_like(positions)
    for i in range(N_BODIES):
        for j in range(N_BODIES):
            if i == j:
                continue
            r_vec = positions[j] - positions[i]
            dist_sq = np.dot(r_vec, r_vec) + eps ** 2
            accelerations[i] += G * masses[j] * r_vec / dist_sq ** 1.5

    deriv = np.empty_like(bodies)
    deriv[:, :3] = velocities
    deriv[:, 3:6] = accelerations
    return deriv.reshape(-1)


def pythagorean_initial_conditions() -> tuple[np.ndarray, np.ndarray]:
    """Classic Pythagorean three-body problem: masses 3, 4, 5 at rest at the
    vertices of a 3-4-5 right triangle.

    Uses the standard coordinates found in the literature (e.g. Szebehely &
    Peters), with ``G = 1`` normalized units.
    """
    masses = np.array([3.0, 4.0, 5.0])
    positions = np.array(
        [
            [1.0, 3.0, 0.0],
            [-2.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
        ]
    )
    velocities = np.zeros((N_BODIES, 3))

    state = np.zeros((N_BODIES, STATE_SIZE_PER_BODY))
    state[:, :3] = positions
    state[:, 3:6] = velocities
    return state.reshape(-1), masses


def random_initial_conditions(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Three equal masses with small random perturbations around a symmetric
    (equilateral triangle) starting layout. Seeded for reproducibility.
    """
    rng = np.random.default_rng(seed)
    masses = np.array([1.0, 1.0, 1.0])

    radius = 1.5
    angles = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
    base_positions = radius * np.column_stack(
        (np.cos(angles), np.sin(angles), np.zeros_like(angles))
    )

    position_jitter = rng.normal(scale=0.15, size=(N_BODIES, 3))
    position_jitter[:, 2] = rng.normal(scale=0.3, size=N_BODIES)
    positions = base_positions + position_jitter

    velocity_jitter = rng.normal(scale=0.1, size=(N_BODIES, 3))

    state = np.zeros((N_BODIES, STATE_SIZE_PER_BODY))
    state[:, :3] = positions
    state[:, 3:6] = velocity_jitter
    return state.reshape(-1), masses


COLLISION_DENSITY = 1.0
DEFAULT_COLLISION_FACTOR = 0.3


def body_radii(masses: np.ndarray, density: float = COLLISION_DENSITY) -> np.ndarray:
    """Approximate each body's physical radius from its mass.

    Bodies are treated as uniform-density spheres, so
    ``radius = (3 * mass / (4 * pi * density)) ** (1/3)``. This gives a
    plausible "size" for otherwise dimensionless point masses, which is used
    to decide when two bodies are close enough to count as a collision.
    """
    return (3.0 * masses / (4.0 * np.pi * density)) ** (1.0 / 3.0)


def detect_collisions(
    positions: np.ndarray,
    radii: np.ndarray,
    collision_factor: float = DEFAULT_COLLISION_FACTOR,
) -> list[dict]:
    """Detect collision / close-encounter events between pairs of bodies.

    ``positions`` has shape ``(frames, n_bodies, 3)``. For each pair of bodies,
    a frame is flagged as "colliding" when the distance between them drops
    below ``collision_factor * (radius_i + radius_j)``. Runs of consecutive
    flagged frames for the same pair are merged into a single event so a
    single close encounter doesn't produce dozens of overlapping effects.

    Returns a list of event dicts sorted by start frame, each with:
      - ``frame``: the first frame of the encounter (when the effect starts)
      - ``closest_frame``: the frame of closest approach within the encounter
      - ``bodies``: ``(i, j)`` tuple of the colliding body indices
      - ``position``: midpoint of the two bodies at closest approach
      - ``distance``: the closest-approach distance
    """
    n_frames, n_bodies, _ = positions.shape
    events: list[dict] = []

    for i in range(n_bodies):
        for j in range(i + 1, n_bodies):
            threshold = collision_factor * (radii[i] + radii[j])
            diffs = positions[:, j] - positions[:, i]
            dists = np.linalg.norm(diffs, axis=1)
            close = dists < threshold

            frame_idx = 0
            while frame_idx < n_frames:
                if not close[frame_idx]:
                    frame_idx += 1
                    continue
                start = frame_idx
                while frame_idx < n_frames and close[frame_idx]:
                    frame_idx += 1
                end = frame_idx  # exclusive
                closest_frame = start + int(np.argmin(dists[start:end]))
                midpoint = (positions[closest_frame, i] + positions[closest_frame, j]) / 2.0
                events.append(
                    {
                        "frame": start,
                        "closest_frame": closest_frame,
                        "bodies": (i, j),
                        "position": midpoint,
                        "distance": float(dists[closest_frame]),
                    }
                )

    events.sort(key=lambda event: event["frame"])
    return events


def total_energy(state: np.ndarray, masses: np.ndarray, G: float = 1.0, eps: float = 1e-3) -> float:
    """Total mechanical energy (kinetic + potential) of the system at a given state."""
    bodies = state.reshape(N_BODIES, STATE_SIZE_PER_BODY)
    positions = bodies[:, :3]
    velocities = bodies[:, 3:6]

    kinetic = 0.0
    for i in range(N_BODIES):
        speed_sq = np.dot(velocities[i], velocities[i])
        kinetic += 0.5 * masses[i] * speed_sq

    potential = 0.0
    for i in range(N_BODIES):
        for j in range(i + 1, N_BODIES):
            r_vec = positions[j] - positions[i]
            dist = np.sqrt(np.dot(r_vec, r_vec) + eps ** 2)
            potential -= G * masses[i] * masses[j] / dist

    return kinetic + potential


def integrate(
    state0: np.ndarray,
    masses: np.ndarray,
    duration: float,
    frames: int,
    G: float = 1.0,
    eps: float = 1e-3,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the system and resample the solution onto a uniform time grid.

    Uses ``solve_ivp`` with ``method="RK45"`` and ``dense_output=True`` so the
    adaptive solver can take whatever steps it needs internally, then evaluates
    the dense solution at ``frames`` evenly spaced times for a constant frame
    rate animation.

    Returns ``(times, states)`` where ``times`` has shape ``(frames,)`` and
    ``states`` has shape ``(frames, 18)``.
    """
    sol = solve_ivp(
        derivatives,
        t_span=(0.0, duration),
        y0=state0,
        args=(masses, G, eps),
        method="RK45",
        dense_output=True,
        rtol=rtol,
        atol=atol,
    )

    times = np.linspace(0.0, duration, frames)
    states = sol.sol(times).T
    return times, states
