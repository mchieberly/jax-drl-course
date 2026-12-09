# Deep reinforcement learning in JAX

**Nine labs and a capstone, about 35–45 hours.** The course assumes you already know backpropagation, optimizers, and basic JAX. It starts with RL problems small enough to solve by hand, then builds toward GPU-resident rollouts and training. For each lab, derive the update, predict what should happen on a tiny example, implement it yourself, and check the result before scaling up.

Use `jax.numpy` for the environments, policy distributions, returns, and losses. Optax can handle optimizer state. Write the PPO trainer and GRU cell yourself so you can trace the math through the whole system.

## Setup

Use Python 3.12 or newer. On Windows with an NVIDIA GPU, run the GPU setup inside WSL2. [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)

```bash
# Linux, WSL2, or macOS
python3 -m venv .venv
source .venv/bin/activate
```

Choose one install command for your backend.

```bash
# CPU
python -m pip install -e ".[dev]"

# NVIDIA GPU on Linux or WSL2
python -m pip install -e ".[dev,cuda13]"
```

Use the `cuda12` extra if your hardware or driver requires CUDA 12. If your distro lacks Python's `venv` module, you can create the environment with `uv venv --python 3.12`, activate it, and use `uv pip install` with the same install arguments.

Run `python -c "import jax; print(jax.devices())"` and check that the device list includes a GPU before collecting GPU benchmarks.

For CPU work in native Windows PowerShell, use the virtual environment's Python directly.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -c "import jax; print(jax.devices())"
```

## Foundations

| Lab | Math and reasoning | Implementation and exit check |
|---|---|---|
| **1. [Bandits and policy gradients](src/jax_drl_course/lab01_bandits)** | Derive the score-function estimator for a categorical policy. Prove that an action-independent baseline leaves its expectation unchanged. | Build a batched Bernoulli bandit and a softmax policy. Compare your sampled gradient against `jax.grad` of the exact expected reward. Measure gradient variance with and without a baseline. |
| **2. [MDPs and Bellman equations](src/jax_drl_course/lab02_mdp)** | Work through returns, value functions, policy evaluation, and Bellman optimality on a three-state MDP. | Implement exact policy evaluation and value iteration from a transition table. Check against hand-computed values and measure the Bellman residual. |
| **3. [Monte Carlo and temporal difference learning](src/jax_drl_course/lab03_td)** | Derive Monte Carlo, TD(0), and n-step targets. Predict how sparse rewards and a poor initial value estimate affect each method. | Train tabular critics on a random walk. Plot value error against the exact solution. Hand-check a genuine terminal transition and an external time limit, including which successor value gets used. [Farama’s termination and truncation guide](https://farama.org/Gymnasium-Terminated-Truncated-Step-API) |
| **4. [Neural policies and batched environments](src/jax_drl_course/lab04_reinforce)** | Extend the bandit derivation to trajectories and derive reward-to-go. Work out the `[time, environment, ...]` shapes before coding. | Write a pure-JAX CartPole environment and train an MLP with REINFORCE. Build a scalar reference, then batch environments with `vmap`, roll over time with `lax.scan`, and compile collection with `jit`. Verify scalar and batched transitions agree with matched keys. |

## Actor–critic and PPO

| Lab | Math and reasoning | Implementation and exit check |
|---|---|---|
| **5. [Actor–critic and GAE](src/jax_drl_course/lab05_gae)** | Derive GAE as a weighted sum of TD residuals. Work out where a value target can bootstrap and where the advantage recursion must stop. | Add a critic to CartPole and implement GAE with a reverse scan. Hand-check true termination, time-limit truncation, and the end of a rollout. At a time limit, bootstrap from the final pre-reset observation while cutting the recursion across the reset. [GAE paper](https://arxiv.org/abs/1506.02438) |
| **6. [PPO from scratch](src/jax_drl_course/lab06_ppo)** | Derive the probability ratio and sketch the clipped objective for positive and negative advantages. Identify which quantities come from the rollout policy and stay fixed across epochs. | Implement minibatch PPO with policy, value, and entropy terms. Test both clipping branches on small arrays, then train on CartPole. Track return, approximate KL, clip fraction, entropy, and critic error. [PPO paper](https://arxiv.org/abs/1707.06347) |
| **7. [Continuous actions](src/jax_drl_course/lab07_continuous_control)** | Derive the log probability of a tanh-squashed diagonal Gaussian using change of variables. Trace the action and its stored log probability from sampling through the PPO update. | Write a torque-limited pendulum in JAX and reuse the PPO trainer. Verify finite log probabilities near saturation and that recomputing log probabilities before the first update gives ratios near one. |

## GPU performance and memory

| Lab | Math and reasoning | Implementation and exit check |
|---|---|---|
| **8. [Measure and optimize the trainer](src/jax_drl_course/lab08_gpu_performance)** | Estimate rollout buffer size from tensor shapes and dtypes. Predict how environment batch size and rollout length affect throughput and memory. | Keep environment state, policy inference, rollouts, and updates on device. Benchmark a Python-driven loop against compiled collection and updates, using identical workloads. Report compile time separately from warmed-up environment steps/sec and full training iteration time. Synchronize with `block_until_ready()` and profile one bottleneck. [JAX benchmarking and profiling](https://docs.jax.dev/en/latest/201/profiling.html) |
| **9. [Recurrent PPO on a memory task](src/jax_drl_course/lab09_recurrent_ppo)** | Derive the GRU update and trace truncated backpropagation through time. Work out what hidden state belongs at an episode start, a sequence chunk boundary, and a rollout boundary. | Build a delayed-cue task where an early observation determines the correct later action. Train a GRU with sequence minibatches, stored initial carries, and episode-reset masks. With rollout parameters, replay a chunk and match its stored log probabilities. Verify that changing pre-reset inputs leaves post-reset outputs unchanged. Compare against a feedforward policy. |

## Capstone · Altitude hold with recurrent PPO

Build a **[fixed-speed 2D flight simulator](src/jax_drl_course/capstone_flight)**. Model altitude, vertical speed, pitch, and a slowly varying vertical gust. The policy commands one bounded pitch-rate action. Pitch affects vertical acceleration, and the simulator integrates forward at a fixed timestep. Start near a target altitude and train the policy to recover from disturbances and hold that altitude. Give the policy altitude error and pitch while hiding vertical speed and gust, so history can help it infer the aircraft’s motion.

1. **Implement and validate the simulator.** Write pure JAX `reset` and `step` functions. Hand-check zero-input behavior at trim, the response to a pitch command, and the episode boundaries. Plot a trajectory from a simple full-state controller to verify that the task is controllable.
2. **Establish the feedforward baseline.** Train the MLP PPO policy from Lab 7 on full observations, then on the restricted observations. Use a reward that penalizes altitude error and control effort. Treat leaving the altitude envelope as termination and reaching the external time limit as truncation.
3. **Train the GRU policy.** Reuse the rollout and sequence-update code from Lab 9. At a time-limit transition, evaluate the final observation with the continuing recurrent carry, then clear the carry for the reset episode.
4. **Evaluate and profile.** Compare the policies on the same held-out initial conditions and gusts, across at least three training seeds and a matched environment-step budget. Report altitude RMSE, fraction of time within a target band, envelope exits, and GPU throughput. Compare the GRU directly with the restricted-observation MLP to see where memory helped.

The final deliverable is a runnable JAX simulator and recurrent PPO trainer, a reproducible evaluation script, and a short report with learning curves, representative flight traces, and one measured performance improvement.
