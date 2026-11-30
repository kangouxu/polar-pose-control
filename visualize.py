import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D
import numpy as np
from simulator import Robot, scenes, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4)#可以改种子
    parser.add_argument("--gif", type=Path)
    args = parser.parse_args()
    robot = Robot()
    params = json.loads(Path(__file__).with_name("gains.json").read_text())
    gains = np.array([[params[k] for k in ("k_rho", "k_alpha", "k_beta")]])
    cases = scenes(np.random.default_rng(args.seed), 1, robot)
    frames = []
    status, _ = simulate(gains, cases, robot, trace=frames)
    poses = np.asarray(frames)[:, 0]
    gap, depth = (float(col[0]) for col in cases[3:])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set(aspect="equal", xlim=(min(-1.4, poses[:, 0].min()-.35), .6),
           ylim=(min(-.85, poses[:, 1].min()-.35), max(.85, poses[:, 1].max()+.35)),
           xlabel="x (m)", ylabel="y (m)")
    for bottom in (gap/2, -gap/2-3):
        ax.add_patch(Rectangle((-depth/2, bottom), depth, 3, color="#475569"))
    ax.plot(0, 0, "+", color="#ca5125", markersize=12)
    ax.arrow(0, 0, .24, 0, width=.008, color="#ca5125", length_includes_head=True)
    trail, = ax.plot([], [], color="#188776")
    body = Rectangle((-robot.length/2, -robot.width/2), robot.length, robot.width,
                     facecolor="#69cabb", edgecolor="#19534c", alpha=.8)
    ax.add_patch(body)
    nose, = ax.plot([], [], color="#123d39", linewidth=3)
    title = ax.set_title("")

    def draw(i):
        x, y, h = poses[i]
        body.set_transform(Affine2D().rotate(h).translate(x, y) + ax.transData)
        nose.set_data([x, x+robot.length/2*np.cos(h)], [y, y+robot.length/2*np.sin(h)])
        trail.set_data(poses[:i+1, 0], poses[:i+1, 1])
        result = status[0, 0] if i == len(poses)-1 else "approaching"
        title.set_text(f"{result}   |   t = {i*robot.dt:.1f} s   |   opening = {gap:.2f} m")

    indices = list(range(0, len(poses), 2))
    if indices[-1] != len(poses)-1:
        indices.append(len(poses)-1)
    animation = FuncAnimation(fig, draw, frames=indices, interval=2000*robot.dt, repeat=False)
    if args.gif:
        animation.save(args.gif, writer=PillowWriter(fps=round(1/(2*robot.dt))))
    else:
        plt.show()


if __name__ == "__main__":
    main()
