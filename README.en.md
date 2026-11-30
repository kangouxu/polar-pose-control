# Polar Pose Control Gain Tuning for a Differential-Drive Robot

This project evaluates whether a single set of polar pose controller gains can guide a differential-drive robot from different starting positions and headings to the center of an opening, aligned perpendicular to the opening and clear of both walls. The cross-entropy method (CEM) searches for three gains in a two-dimensional simulation.

## Trajectory Demo

![Top-down animation of the robot approaching the center of the opening](gate_demo.gif)

The green rectangle represents the robot footprint. The short dark line shows the robot's heading. The orange marker and arrow show the target position and desired heading.

## Control and Simulation

Every 50 ms, the controller updates the linear velocity and angular velocity based on the robot's current pose relative to the target.

```text
v = k_rho * rho
w = k_alpha * alpha + k_beta * beta
```

`rho` is the distance to the center of the opening, `alpha` is the signed angle from the robot's heading to the bearing to the target, and `beta` is the signed angle from that bearing to the desired heading. The simulation limits the robot's linear and angular velocities as well as the linear speeds of both wheels.

The robot has a rectangular footprint measuring 0.50 m by 0.36 m. Two rectangular walls with finite thickness form the opening. Collision detection uses the separating axis theorem. At the midpoint of each time step, the simulator expands the robot's footprint to conservatively cover the area swept over the entire step.

- **Success** occurs if the heading error is at most 5° when the robot center first comes within 3 cm of the target at the end of a step, and the step passes the collision check.
- **Collision, heading error above tolerance, and timeout** are recorded separately. Each rollout simulates up to 20 seconds.

## Gain Search

CEM runs for eight iterations. In each iteration, 32 candidate gain sets are sampled and evaluated on the same batch of 48 random scenarios. The scenarios vary in initial distance, lateral offset, heading, opening width, and wall thickness.

Candidates are ranked by fewest collisions first, then most successes, then shortest mean completion time among successful runs. The top six candidates update the sampling distribution for the next iteration. The best candidate from each iteration is then reevaluated on a shared batch of 192 additional scenarios to select the final gains.

## Evaluation Results

![Test outcomes, completion-time histogram, and success rates grouped by opening width](evaluation.png)

The following results use the gains supplied in `gains.json` and 1,000 randomly generated evaluation scenarios with seed `2027`.

| Metric | Result |
| --- | ---: |
| Successful runs | 992 / 1,000 (99.2%) |
| Collisions | 8 / 1,000 (0.8%) |
| Heading errors above tolerance / timeouts | 0 / 0 |
| Mean completion time for successful runs | 10.66 s |
| Median / 95th-percentile completion time for successful runs | 10.70 s / 12.05 s |

These results apply to the current scenario distribution and the ideal differential-drive kinematic model. The controller commands forward motion, and initial headings in training and evaluation are sampled within approximately ±63°. The target is near the center of the opening. Verifying that the entire robot clears the opening is a separate task.

## Running the Project

Run the commands from the project directory in a Python environment with NumPy and Matplotlib. Install the dependencies with `python -m pip install numpy matplotlib` if needed.

| Command | Purpose |
| --- | --- |
| `python train.py` | Search for gains, run the post-training test, and overwrite `gains.json` |
| `python evaluate.py` | Load `gains.json`, report metrics, and generate `evaluation.png` |
| `python visualize.py` | Animate one trajectory |
| `python visualize.py --seed 42 --gif gate_demo.gif` | Export the demo animation |

In VS Code, select a Python interpreter, open `train.py` or `evaluate.py`, and press **F5**. Set the training seed at the top of `train.py`. Set the evaluation seed and scenario count at the top of `evaluate.py`. Configure the robot dimensions, speed limits, and simulation time step in `Robot` in `simulator.py`.
