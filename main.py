"""CLI entry point: physics -> visualize -> HTML output."""

from __future__ import annotations

import argparse

import physics
import visualize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate and visualize a chaotic three-body gravitational system."
    )
    parser.add_argument(
        "--scenario",
        choices=["pythagorean", "random"],
        default="pythagorean",
        help="Initial condition scenario to simulate (default: pythagorean).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed, only used with --scenario random (default: 0).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=70.0,
        help="Simulated time units to run (default: 70).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=300,
        help="Number of animation frames to resample onto (default: 300).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="three_body.html",
        help="Output HTML file path (default: three_body.html).",
    )
    parser.add_argument(
        "--theme",
        choices=["dark", "light"],
        default="dark",
        help="Plotly theme (default: dark).",
    )
    parser.add_argument(
        "--no-trail",
        action="store_true",
        help="Disable motion trails (trails are enabled by default).",
    )
    parser.add_argument(
        "--collision-factor",
        type=float,
        default=physics.DEFAULT_COLLISION_FACTOR,
        help=(
            "Sensitivity for detecting collisions/close encounters, as a "
            "multiplier on the bodies' combined radii (default: "
            f"{physics.DEFAULT_COLLISION_FACTOR})."
        ),
    )
    parser.add_argument(
        "--no-collision-effects",
        action="store_true",
        help="Disable spark/flash collision animations (collisions are still detected and reported).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.scenario == "pythagorean":
        state0, masses = physics.pythagorean_initial_conditions()
    else:
        state0, masses = physics.random_initial_conditions(seed=args.seed)

    times, states = physics.integrate(state0, masses, args.duration, args.frames)

    start_energy = physics.total_energy(states[0], masses)
    end_energy = physics.total_energy(states[-1], masses)
    relative_drift = abs(end_energy - start_energy) / abs(start_energy) * 100

    print(f"Scenario: {args.scenario}")
    print(f"Start total energy: {start_energy:.6f}")
    print(f"End total energy:   {end_energy:.6f}")
    print(f"Relative energy drift: {relative_drift:.3f}%")

    positions = states.reshape(args.frames, physics.N_BODIES, physics.STATE_SIZE_PER_BODY)[
        :, :, :3
    ]

    radii = physics.body_radii(masses)
    collisions = physics.detect_collisions(positions, radii, collision_factor=args.collision_factor)
    print(f"Collision/close-encounter events detected: {len(collisions)}")
    for event in collisions:
        i, j = event["bodies"]
        print(
            f"  t={times[event['closest_frame']]:.2f}: "
            f"Body {i + 1} & Body {j + 1} (closest distance {event['distance']:.4f})"
        )

    fig = visualize.build_figure(
        times,
        positions,
        masses,
        theme=args.theme,
        trail=not args.no_trail,
        collisions=collisions,
        show_collision_effects=not args.no_collision_effects,
    )

    fig.write_html(args.output)
    print(f"Output written to: {args.output}")


if __name__ == "__main__":
    main()
