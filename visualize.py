"""Builds the animated 3D Plotly figure for the three-body simulation."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

BODY_COLORS = ["#e74c3c", "#2ecc71", "#3498db"]  # red, green, blue
BODY_NAMES = ["Body 1", "Body 2", "Body 3"]

MIN_MARKER_SIZE = 8
MAX_MARKER_SIZE = 22

# Collision / close-encounter effect tuning.
COLLISION_EFFECT_FRAMES = 10
COLLISION_SPARK_COUNT = 18
COLLISION_SPARK_COLOR = "#ffd166"
COLLISION_FLASH_COLOR = "#ffffff"
COLLISION_FLASH_BOOST = 1.7  # peak marker size multiplier at moment of impact


def _marker_sizes(masses: np.ndarray) -> list[float]:
    max_mass = np.max(masses)
    return [
        MIN_MARKER_SIZE + (MAX_MARKER_SIZE - MIN_MARKER_SIZE) * (m / max_mass)
        for m in masses
    ]


def _axis_range(positions: np.ndarray) -> tuple[float, float]:
    span = np.max(np.abs(positions))
    padding = span * 0.15 if span > 0 else 1.0
    return -span - padding, span + padding


def _spark_directions(seed: int, count: int = COLLISION_SPARK_COUNT) -> np.ndarray:
    """Deterministic, roughly-uniform unit vectors used to radiate collision sparks."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 3))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return directions / norms


def _collision_spark_trace(
    directions: np.ndarray, center: np.ndarray, progress: float, max_radius: float
) -> go.Scatter3d:
    """A radial burst of fading sparks representing an impact/close encounter."""
    points = center + directions * max_radius * progress
    opacity = max(0.0, 1.0 - progress)
    size = 7.0 * (1.0 - 0.4 * progress)

    return go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode="markers",
        marker=dict(size=size, color=COLLISION_SPARK_COLOR, opacity=opacity),
        showlegend=False,
        hoverinfo="skip",
        name="Collision",
    )


def _collision_label_trace(center: np.ndarray, progress: float) -> go.Scatter3d:
    """A fading "Collision!" text callout at the encounter location."""
    return go.Scatter3d(
        x=[center[0]],
        y=[center[1]],
        z=[center[2]],
        mode="text",
        text=["Collision!"],
        textposition="top center",
        textfont=dict(size=14, color=COLLISION_SPARK_COLOR),
        opacity=max(0.0, 1.0 - progress),
        showlegend=False,
        hoverinfo="skip",
    )


def _active_collision_effects(
    frame_idx: int, collisions: list[dict], effect_frames: int
) -> list[tuple[int, dict, float]]:
    """Collision events whose burst effect is still playing at ``frame_idx``."""
    active = []
    for event_idx, event in enumerate(collisions):
        start = event["frame"]
        end = start + effect_frames
        if start <= frame_idx < end:
            progress = (frame_idx - start) / effect_frames
            active.append((event_idx, event, progress))
    return active


def build_figure(
    times: np.ndarray,
    positions: np.ndarray,
    masses: np.ndarray,
    theme: str = "dark",
    trail: bool = True,
    collisions: list[dict] | None = None,
    show_collision_effects: bool = True,
) -> go.Figure:
    """Build an animated 3D Plotly figure of the three bodies moving through space.

    ``positions`` has shape ``(frames, n_bodies, 3)``. ``collisions`` is an
    optional list of collision events (see ``physics.detect_collisions``);
    when provided and ``show_collision_effects`` is true, each event plays a
    brief spark-burst / flash / label animation starting at its frame.

    Returns a ``go.Figure`` with a Play/Pause button and time slider.
    """
    n_frames, n_bodies, _ = positions.shape
    marker_sizes = _marker_sizes(masses)
    axis_min, axis_max = _axis_range(positions)
    burst_radius = (axis_max - axis_min) * 0.05
    collisions = collisions or []

    # Precompute each event's active-effect window once per frame (instead of
    # recomputing it once for `max_concurrent_effects` and again inside
    # `frame_data`) and cache each event's deterministic spark directions
    # (instead of regenerating the same random unit vectors on every one of
    # the `COLLISION_EFFECT_FRAMES` frames the event is active).
    active_effects_by_frame: list[list[tuple[int, dict, float]]] = [[] for _ in range(n_frames)]
    spark_directions_by_event: dict[int, np.ndarray] = {}
    if show_collision_effects and collisions:
        for idx in range(n_frames):
            active_effects_by_frame[idx] = _active_collision_effects(idx, collisions, COLLISION_EFFECT_FRAMES)
        spark_directions_by_event = {
            event_idx: _spark_directions(seed=event_idx) for event_idx in range(len(collisions))
        }

    # Plotly frames map trace patches to trace indices positionally, so every
    # frame must emit the same number of traces. Reserve enough collision
    # effect "slots" (spark burst + label, per slot) for the busiest frame and
    # pad unused slots with empty invisible traces on quieter frames.
    max_concurrent_effects = max((len(effects) for effects in active_effects_by_frame), default=0)

    def empty_collision_slot() -> go.Scatter3d:
        return go.Scatter3d(x=[], y=[], z=[], mode="markers", showlegend=False, hoverinfo="skip")

    def marker_trace(body_idx: int, frame_idx: int, flash_progress: float | None = None) -> go.Scatter3d:
        pos = positions[frame_idx, body_idx]
        marker = dict(size=marker_sizes[body_idx], color=BODY_COLORS[body_idx])
        if flash_progress is not None:
            fade = 1.0 - flash_progress
            marker["size"] = marker_sizes[body_idx] * (1.0 + fade * (COLLISION_FLASH_BOOST - 1.0))
            marker["line"] = dict(color=COLLISION_FLASH_COLOR, width=6 * fade)
        return go.Scatter3d(
            x=[pos[0]],
            y=[pos[1]],
            z=[pos[2]],
            mode="markers",
            marker=marker,
            name=BODY_NAMES[body_idx],
            showlegend=frame_idx == 0,
        )

    def trail_trace(body_idx: int, frame_idx: int) -> go.Scatter3d:
        path = positions[: frame_idx + 1, body_idx]
        return go.Scatter3d(
            x=path[:, 0],
            y=path[:, 1],
            z=path[:, 2],
            mode="lines",
            line=dict(color=BODY_COLORS[body_idx], width=3),
            opacity=0.4,
            showlegend=False,
            hoverinfo="skip",
        )

    def frame_data(frame_idx: int) -> list[go.Scatter3d]:
        data: list[go.Scatter3d] = []
        if trail:
            for body_idx in range(n_bodies):
                data.append(trail_trace(body_idx, frame_idx))

        active_effects = active_effects_by_frame[frame_idx]
        flash_progress: dict[int, float] = {}
        for _, event, progress in active_effects:
            for body_idx in event["bodies"]:
                flash_progress[body_idx] = min(flash_progress.get(body_idx, progress), progress)

        for body_idx in range(n_bodies):
            data.append(marker_trace(body_idx, frame_idx, flash_progress.get(body_idx)))

        for slot in range(max_concurrent_effects):
            if slot < len(active_effects):
                event_idx, event, progress = active_effects[slot]
                directions = spark_directions_by_event[event_idx]
                data.append(_collision_spark_trace(directions, event["position"], progress, burst_radius))
                data.append(_collision_label_trace(event["position"], progress))
            else:
                data.append(empty_collision_slot())
                data.append(empty_collision_slot())

        return data

    frames = [
        go.Frame(data=frame_data(frame_idx), name=str(frame_idx))
        for frame_idx in range(n_frames)
    ]
    initial_data = frames[0].data

    template = "plotly_dark" if theme == "dark" else "plotly_white"

    fig = go.Figure(data=initial_data, frames=frames)

    slider_steps = [
        dict(
            method="animate",
            args=[
                [str(frame_idx)],
                dict(
                    mode="immediate",
                    frame=dict(duration=0, redraw=True),
                    transition=dict(duration=0),
                ),
            ],
            label=f"{times[frame_idx]:.1f}",
        )
        for frame_idx in range(n_frames)
    ]

    fig.update_layout(
        template=template,
        title="Chaotic Three-Body Orbital Simulator",
        scene=dict(
            xaxis=dict(range=[axis_min, axis_max], title="x"),
            yaxis=dict(range=[axis_min, axis_max], title="y"),
            zaxis=dict(range=[axis_min, axis_max], title="z"),
            aspectmode="cube",
        ),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.05,
                y=0.05,
                xanchor="left",
                yanchor="top",
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=40, redraw=True),
                                transition=dict(duration=0),
                                fromcurrent=True,
                            ),
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(duration=0, redraw=False),
                                mode="immediate",
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                currentvalue=dict(prefix="t = "),
                pad=dict(t=50),
                steps=slider_steps,
            )
        ],
    )

    return fig
