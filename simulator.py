from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Robot:
    length: float = 0.50  #车长
    width: float = 0.36  #车宽
    track: float = 0.30     #轮距
    max_wheel_speed: float = 0.65  #轮速上限
    max_speed: float = 0.55#车速上限
    max_turn: float = 2.0#角速度
    dt: float = 0.05#步长
    timeout: float = 20.0   #最大仿真时间


def scenes(rng, count, robot):  #生成场景用于训练
    # Gate centre is (0,0), desired heading is +x. Two rectangular walls.
    return (rng.uniform(-2.5, -0.70, count), rng.uniform(-1, 1, count),
            rng.uniform(-1.1, 1.1, count),
            rng.uniform(robot.width + 0.06, robot.width + 0.55, count),
            rng.uniform(0.08, 0.35, count))


def wrap(angle):  #归一到(-pi，pi]
    return (angle + np.pi) % (2 * np.pi) - np.pi


def control(x, y, heading, gains, robot): #控制器
    kr, ka, kb = gains.T
    bearing = np.arctan2(-y, -x)
    v = np.minimum(kr * np.hypot(x, y), robot.max_speed)
    w = np.clip(ka * wrap(bearing - heading) + kb * wrap(-bearing),
                -robot.max_turn, robot.max_turn)
    peak = np.abs(v) + np.abs(w) * robot.track / 2
    scale = np.maximum(1, peak / robot.max_wheel_speed)
    return v / scale, w / scale


def collision(x, y, heading, gap, depth, robot, padding=0): #碰撞检测
    c, s = np.cos(heading), np.sin(heading)
    a, b = robot.length / 2 + padding, robot.width / 2 + padding
    hx, hy = depth / 2, 1.5  # each wall extends 3 m from the opening
    dx = x  # gate plane bisects wall depth
    hit = np.zeros_like(x, dtype=bool)
    for side in (-1, 1):
        dy = y - side * (gap / 2 + hy)
        hit |= ((np.abs(dx) <= hx + a * abs(c) + b * abs(s))
                & (np.abs(dy) <= hy + a * abs(s) + b * abs(c))
                & (abs(dx*c + dy*s) <= a + hx*abs(c) + hy*abs(s))
                & (abs(-dx*s + dy*c) <= b + hx*abs(s) + hy*abs(c)))
    return hit


def simulate(gains, cases, robot, trace=None):
    x, y, h, gap, depth = [np.tile(col, len(gains)) for col in cases]
    gains = np.repeat(gains, len(cases[0]), axis=0)
    status = np.full(len(x), 'timeout', dtype='<U10')
    live = ~collision(x, y, h, gap, depth, robot)
    status[~live] = 'collision'
    elapsed = np.zeros_like(x)
    if trace is not None:
        trace.append(np.column_stack((x, y, h)))
    for _ in range(round(robot.timeout / robot.dt)):
        if not live.any():
            break
        v, w = control(x, y, h, gains, robot)
        v, w = v * live, w * live
        half = robot.dt / 2
        def advance(t):
            angle = w*t/2
            travel = v*t*np.sinc(angle/np.pi)
            return x+travel*np.cos(h+angle), y+travel*np.sin(h+angle), h+2*angle
        mx, my, mh = advance(half)
        pad = half*(abs(v) + abs(w)*np.hypot(robot.length, robot.width)/2)
        hit = live & collision(mx, my, mh, gap, depth, robot, pad)
        x, y, h = advance(robot.dt)
        if trace is not None:
            trace.append(np.column_stack((x, y, h)))
        elapsed += live * robot.dt
        arrived = live & ~hit & (np.hypot(x, y) <= 0.03)
        status[hit] = 'collision'
        status[arrived] = 'angle'
        status[arrived & (abs(wrap(h)) <= np.deg2rad(5))] = 'success'
        live &= ~(hit | arrived)
    shape = (-1, len(cases[0]))
    return status.reshape(shape), elapsed.reshape(shape)
