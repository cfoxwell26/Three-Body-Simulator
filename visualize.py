"""Builds the animated 3D Plotly figure for the three-body simulation."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

BODY_COLORS = ["#e74c3c", "#2ecc71", "#3498db"]  # red, green, blue
BODY_NAMES = ["Body 1", "Body 2", "Body 3"]

MIN_MARKER_SIZE = 8
MAX_MARKER_SIZE = 22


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


def build_figure(
    times: np.ndarray,
    positions: np.ndarray,
    masses: np.ndarray,
    theme: str = "dark",
    trail: bool = True,
) -> go.Figure:
    """Build an animated 3D Plotly figure of the three bodies moving through space.

    ``positions`` has shape ``(frames, n_bodies, 3)``. Returns a ``go.Figure``
    with a Play/Pause button and time slider.
    """
    n_frames, n_bodies, _ = positions.shape
    marker_sizes = _marker_sizes(masses)
    axis_min, axis_max = _axis_range(positions)

    def marker_trace(body_idx: int, frame_idx: int) -> go.Scatter3d:
        pos = positions[frame_idx, body_idx]
        return go.Scatter3d(
            x=[pos[0]],
            y=[pos[1]],
            z=[pos[2]],
            mode="markers",
            marker=dict(size=marker_sizes[body_idx], color=BODY_COLORS[body_idx]),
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
        for body_idx in range(n_bodies):
            data.append(marker_trace(body_idx, frame_idx))
        return data

    initial_data = frame_data(0)
    frames = [
        go.Frame(data=frame_data(frame_idx), name=str(frame_idx))
        for frame_idx in range(n_frames)
    ]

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
