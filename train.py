import json
from pathlib import Path
import numpy as np
from simulator import Robot, scenes, simulate

SEED = 42

def rank(status, elapsed):
    success = status == 'success'
    hits = (status == 'collision').sum(axis=1)
    count = success.sum(axis=1)
    mean_time = (elapsed * success).sum(axis=1) / np.maximum(count, 1)
    return np.lexsort((mean_time, -count, hits))


def train(rng, robot):
    # Sample positive kr, excess ka over kr, and magnitude of negative kb.
    low = np.array([0.2, 0.2, 0.1])
    high = np.array([2.0, 7.0, 5.0])
    mean, spread = (low + high)/2, (high - low)/3
    finalists = []
    for _ in range(8):
        samples = np.clip(rng.normal(mean, spread, (32, 3)), low, high)
        gains = samples.copy()
        gains[:, 1] += gains[:, 0]
        gains[:, 2] *= -1
        order = rank(*simulate(gains, scenes(rng, 48, robot), robot))
        elite = samples[order[:6]]
        finalists.append(gains[order[0]])
        mean = elite.mean(axis=0)
        spread = np.maximum(elite.std(axis=0), 0.03*(high-low))
    finalists = np.array(finalists)
    order = rank(*simulate(finalists, scenes(rng, 192, robot), robot))
    return finalists[order[0]]


if __name__ == '__main__':
    robot = Robot()
    training, testing = map(np.random.default_rng, np.random.SeedSequence(SEED).spawn(2))
    gains = train(training, robot)
    cases = scenes(testing, 512, robot)
    status, elapsed = simulate(np.array([[0.8, 4, -1], gains]), cases, robot)
    print('Selected gains:', gains.tolist())
    for label, row in zip(['baseline', 'CEM'], status):
        print(label, {key: int(sum(row == key)) for key in
                      ['success', 'collision', 'angle', 'timeout']})
    output_path = Path(__file__).with_name('gains.json')
    with output_path.open('w', encoding='utf-8') as output:
        json.dump(dict(zip(['k_rho','k_alpha','k_beta'], gains)), output, indent=2)
