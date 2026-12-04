import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.widgets import Slider
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulator import Robot

ROBOT = Robot()
WALL_LENGTH = 3.0
MAX_RANGE = 8.0  #最大测距距离
ANGLES = np.deg2rad(np.linspace(-110, 110, 441))
SENSOR_OFFSET = np.array([0.14, 0.04])  # Forward and left, in metres.
SENSOR_YAW = np.deg2rad(5)


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def walls(gap, depth):
    return [(-depth / 2, y, depth, WALL_LENGTH)
            for y in (-gap / 2 - WALL_LENGTH, gap / 2)]


def segments(rectangles):
    for x, y, width, height in rectangles:
        corners = np.array([[x, y], [x + width, y],
                            [x + width, y + height], [x, y + height]])
        yield from zip(corners, np.roll(corners, -1, axis=0))


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def scan(origin, heading, rectangles):
    bearings = heading + ANGLES
    rays = np.column_stack((np.cos(bearings), np.sin(bearings)))
    ranges = np.full(len(rays), np.inf)
    for a, b in segments(rectangles):
        edge = b - a
        denominator = cross(rays, edge)
        nonparallel = np.abs(denominator) > 1e-10
        t = np.divide(cross(a - origin, edge), denominator,
                      out=np.full(len(rays), np.inf), where=nonparallel)
        u = np.divide(cross(a - origin, rays), denominator,
                      out=np.full(len(rays), np.inf), where=nonparallel)
        valid = (t >= 0) & (t <= MAX_RANGE) & (u >= -1e-10) & (u <= 1 + 1e-10)
        ranges = np.minimum(ranges, np.where(valid, t, np.inf))
    return ranges, rays


def fit_lines(points):
    """Split ordered returns at corners, then fit each straight piece."""
    if len(points) < 5:
        return
    chord = points[-1] - points[0]
    length = np.linalg.norm(chord)
    if length < 1e-9:
        return
    errors = np.abs(cross(points - points[0], chord / length))
    split = int(np.argmax(errors))
    if errors[split] > 0.018:
        yield from fit_lines(points[:split + 1])
        yield from fit_lines(points[split:])
    elif length >= 0.20:
        center = points.mean(axis=0)
        _, _, axes = np.linalg.svd(points - center, full_matrices=False)
        direction = axes[0]
        limits = (points[[0, -1]] - center) @ direction
        yield center + limits[:, None] * direction, direction


def detect_gate(ranges):
    """Estimate an entrance from scan ranges and beam angles alone."""
    hits = np.flatnonzero(np.isfinite(ranges))
    distances = ranges[hits]
    bearings = ANGLES[hits]
    points = distances[:, None] * np.column_stack((np.cos(bearings), np.sin(bearings)))
    spacing = np.linalg.norm(np.diff(points, axis=0), axis=1)
    splits = np.flatnonzero((np.diff(hits) > 1) | (spacing > 0.12)) + 1
    lines = [line for run in np.split(points, splits) for line in fit_lines(run)]

    candidates = []
    for i, (first, tangent) in enumerate(lines):
        for second, other_tangent in lines[i + 1:]:
            if abs(tangent @ other_tangent) < np.cos(np.deg2rad(6)):
                continue
            if np.max(np.abs(cross(second - first[0], tangent))) > 0.03:
                continue
            start, end = first[1], second[0]
            along = (end - start) @ tangent
            width = abs(along)
            if not ROBOT.width <= width <= 1.05:
                continue
            delta = points - start
            fraction = (delta @ tangent) / along
            occupied = ((fraction > 0.10) & (fraction < 0.90)
                        & (np.abs(cross(delta, tangent)) < 0.025))
            if occupied.any():
                continue
            end_on_first = start + along * tangent
            center = (start + end_on_first) / 2
            normal = np.array([-tangent[1], tangent[0]])
            if normal @ center < 0:
                normal = -normal
            candidates.append((np.linalg.norm(center), start, end_on_first, normal))
    if candidates:
        _, left, right, normal = min(candidates, key=lambda item: item[0])
        return left, right, normal
    return None


def demo(output):
    fig, (view, profile, cloud) = plt.subplots(1, 3, figsize=(16, 6))
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.30, wspace=0.34)
    controls = [
        ("Car x (m)", -2.5, -0.70, -1.65),
        ("Car y (m)", -1.0, 1.0, -0.40),
        ("Car yaw (deg)", -60, 60, 12),
        ("Gap (m)", ROBOT.width + 0.06, ROBOT.width + 0.55, 0.68),
        ("Wall depth (m)", 0.08, 0.35, 0.24),
    ]
    sliders = [Slider(fig.add_axes([0.24, 0.22 - index * 0.04, 0.60, 0.025]),
                      label, low, high, valinit=initial)
               for index, (label, low, high, initial) in enumerate(controls)]

    def draw(_=None):
        x, y, yaw, gap, depth = [slider.val for slider in sliders]
        center = np.array([x, y])
        heading = np.deg2rad(yaw)
        body_rotation = rotation(heading)
        origin = center + body_rotation @ SENSOR_OFFSET
        sensor_heading = heading + SENSOR_YAW
        rectangles = walls(gap, depth)
        ranges, rays = scan(origin, sensor_heading, rectangles)
        hit = np.isfinite(ranges)
        returns = origin + ranges[hit, None] * rays[hit]

        view.clear()
        profile.clear()
        cloud.clear()
        sensor_points = (returns - origin) @ rotation(sensor_heading)
        cloud.scatter(*sensor_points[::4].T, s=9, color="#0891b2", label="Measured points")
        cloud.scatter(0, 0, s=35, color="#fbbf24", edgecolors="#78350f",
                      label="Sensor origin", zorder=5)
        cloud.axhline(0, color="#94a3b8", linewidth=0.8)
        cloud.axvline(0, color="#94a3b8", linewidth=0.8)
        for wall_x, wall_y, width, height in rectangles:
            view.add_patch(Rectangle((wall_x, wall_y), width, height, color="#475569"))
        half = np.array([ROBOT.length, ROBOT.width]) / 2
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
        sensor_from_body = rotation(-SENSOR_YAW)
        car_in_sensor = -sensor_from_body @ SENSOR_OFFSET
        forward_in_sensor = sensor_from_body[:, 0]
        sensor_corners = car_in_sensor + corners @ sensor_from_body.T
        # Include the patch in the autoscaled limits even if there are no returns.
        cloud.add_patch(Polygon(sensor_corners, facecolor="#bfdbfe",
                                edgecolor="#2563eb", label="Car body"))
        cloud.scatter(*car_in_sensor, color="#1e3a8a", s=16, zorder=6)
        cloud.annotate("", car_in_sensor + 0.34 * forward_in_sensor, car_in_sensor,
                       arrowprops={"arrowstyle": "->", "color": "#1e3a8a",
                                   "linewidth": 1.8}, zorder=6)
        view.add_patch(Polygon(center + corners @ body_rotation.T, color="#60a5fa"))
        view.add_patch(Circle(origin, 0.038, facecolor="#fbbf24", edgecolor="#78350f", zorder=5))
        view.scatter(*center, color="#1e3a8a", s=14, zorder=6)
        view.annotate("", center + 0.32 * body_rotation[:, 0], center,
                      arrowprops={"arrowstyle": "->", "color": "#1e3a8a"}, zorder=6)

        beam_ends = origin + np.where(hit, ranges, MAX_RANGE)[:, None] * rays
        for mask, color, alpha in [(hit, "#0891b2", 0.26), (~hit, "#94a3b8", 0.16)]:
            indices = np.flatnonzero(mask)[::5]
            beam_segments = np.stack((np.broadcast_to(origin, beam_ends[indices].shape),
                                      beam_ends[indices]), axis=1)
            view.add_collection(LineCollection(beam_segments, colors=color, alpha=alpha,
                                               linewidths=0.65))
        view.scatter(*returns.T, s=6, color="#0891b2", zorder=4)
        degrees = np.rad2deg(ANGLES)
        profile.plot(degrees, np.where(hit, ranges, np.nan), color="#0891b2", label="Wall return")

        gate = detect_gate(ranges)
        status = "Entrance unresolved"
        if gate is not None:
            first, second, normal = gate
            endpoints = np.array([first, second])
            cloud.plot(*endpoints.T, "o--", color="#ea580c", label="Detected entrance")
            sensor_midpoint = endpoints.mean(axis=0)
            cloud.annotate("", sensor_midpoint + 0.34 * normal, sensor_midpoint,
                           arrowprops={"arrowstyle": "->", "color": "#ea580c"})
            world = origin + endpoints @ rotation(sensor_heading).T
            midpoint = world.mean(axis=0)
            body_goal = body_rotation.T @ (midpoint - center)
            body_normal = rotation(SENSOR_YAW) @ normal
            goal_yaw = np.rad2deg(np.arctan2(body_normal[1], body_normal[0]))
            view.plot(*world.T, "o--", color="#ea580c", zorder=7)
            view.annotate("", midpoint + 0.34 * rotation(sensor_heading) @ normal, midpoint,
                          arrowprops={"arrowstyle": "->", "color": "#ea580c"}, zorder=7)
            for point in endpoints:
                profile.axvline(np.rad2deg(np.arctan2(point[1], point[0])),
                                color="#ea580c", linestyle="--", alpha=0.8)
            status = (f"Car frame: x={body_goal[0]:.2f} m, "
                      f"y={body_goal[1]:.2f} m\n"
                      f"Heading {goal_yaw:+.1f} deg   |   Width {np.linalg.norm(second-first):.2f} m")

        view.set(xlim=(-2.95, 0.9), ylim=(-2.15, 2.15), aspect="equal",
                 title="Top view · walls, car and range sensor",
                 xlabel="World x (m)", ylabel="World y (m)")
        range_top = max(1.0, 1.10 * ranges[hit].max()) if hit.any() else MAX_RANGE
        profile.set(xlim=(-110, 110), ylim=(0, range_top),
                    title="Range by beam angle", xlabel="Angle in sensor frame (deg)",
                    ylabel="Range (m)")
        cloud.set(title="Cartesian scan points", xlabel="Sensor x (m)",
                  ylabel="Sensor y (m)", aspect="equal")
        cloud.margins(0.12)
        cloud.legend(loc="best", fontsize=8)
        for axis in (view, profile, cloud):
            axis.grid(alpha=0.18)
        profile.legend(loc="center right", fontsize=8)
        profile.text(0.03, 0.05, status, transform=profile.transAxes, fontsize=9,
                     bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "pad": 5})
        fig.canvas.draw_idle()

    for slider in sliders:
        slider.on_changed(draw)
    draw()
    if output:
        fig.savefig(output, dpi=160)
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="Save the initial frame to a PNG.")
    demo(parser.parse_args().save)
