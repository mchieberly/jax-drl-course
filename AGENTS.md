# Repository Guidelines

## Project Structure

`jax_drl_course/` contains nine lab packages, from `lab01_bandits/` through `lab09_recurrent_ppo/`, and the altitude-hold capstone in `capstone_flight/`. The packages currently contain introductory docstrings. Place implementations in the package for the relevant exercise and use `README.md` for derivations, implementation goals, and exit checks. Keep generated training runs, checkpoints, and profiles in the ignored root directories `runs/`, `checkpoints/`, and `profiles/`.

## Build, Test, and Development Commands

Run these from the repository root with uv. `.python-version` selects Python 3.12.

- `uv sync --locked` installs the locked dependencies and pytest in `.venv`.
- `uv run --locked python -c "import jax; print(jax.devices())"` checks which devices JAX can use.
- `uv run --locked python -m jax_drl_course.<lab_package>.<module>` runs an implemented lab module. Replace the placeholders with its actual package and module names.
- `uv run --locked pytest` runs the test suite as tests are added.
- `uv build` builds a wheel and source distribution in `dist/`.

On Linux or WSL2, pass `--extra cuda13` or `--extra cuda12` to both `uv sync` and `uv run` for NVIDIA GPU work. Add `--extra capstone` when using Flax NNX.

## Coding Style and Naming

Use four-space indentation and `snake_case` for modules, functions, and variables. Follow the `labNN_topic` package naming pattern. Use `jax.numpy` for environment dynamics, policy distributions, returns, and losses. Keep environment functions pure, thread PRNG keys explicitly, and document rollout axes as `[time, environment, ...]`. Implement the PPO trainer and GRU cell directly for the core exercises. Use Optax for optimizer state.

## Testing Guidelines

Place new pytest files in `tests/` and name files and test functions `test_*`. Translate the relevant README exit checks into small, deterministic cases. For example, compare scalar and batched transitions with matching keys, and test termination and time-limit truncation separately when verifying GAE.

## Commits and Pull Requests

Recent commits use short, lowercase subjects such as `scaffolding` and `capstone extra`. Keep subjects concise and name the affected lab or capstone when helpful. In a pull request, describe the behavior changed, list the checks you ran, and link any related issue. For benchmark changes, record the device and workload and report compile time separately from warmed-up throughput.
