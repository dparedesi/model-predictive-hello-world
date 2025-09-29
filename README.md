# Model-Predictive Control: Hello World

A simple introduction to Model-Predictive Control (MPC) with practical examples.

## Overview

This repository demonstrates basic Model-Predictive Control concepts through simple, understandable examples. MPC uses a model of the system to predict future behavior and optimize control actions over a finite horizon.

## Key Concepts

- **World Model**: Internal representation of how the environment evolves
- **Planning Horizon**: How far into the future we predict and optimize
- **Cost Function**: What we're trying to minimize/maximize
- **Receding Horizon**: Re-plan at each step with updated information

## Examples

1. **Simple Pendulum** - Balance an inverted pendulum using MPC
2. **Cart-Pole** - Classic control problem solved with model-based planning
3. **Path Following** - Robot navigation using predictive control

## Installation

```bash
# Clone the repository
git clone https://github.com/dparedesi/model-predictive-hello-world.git
cd model-predictive-hello-world

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

**Option 1: Run the demo script (Recommended)**
```bash
# Run all examples with visualizations
python demo.py

# Quick test (faster, fewer steps)
python demo.py --quick

# Run specific example only
python demo.py --example 1  # 1=pendulum, 2=cart-pole, 3=path-following

# Run unit tests only
python demo.py --tests-only
```

**Option 2: Run individual examples**
```bash
# Simple pendulum
python examples/simple_pendulum.py

# Cart-pole balancing
python examples/cart_pole.py

# Robot path following
python examples/path_following.py
```

**Option 3: Interactive tutorial**
```bash
jupyter notebook notebooks/mpc_tutorial.ipynb
```

**Option 4: Python code**
```python
from examples.simple_pendulum import PendulumMPC

# Create and run a simple MPC controller
controller = PendulumMPC(horizon=20, dt=0.05)
controller.run_simulation(steps=200)
```

## Project Structure

```
model-predictive-hello-world/
├── src/
│   ├── mpc/
│   │   ├── __init__.py
│   │   ├── controller.py      # Base MPC controller
│   │   └── world_model.py     # World model abstractions
│   └── utils/
│       ├── __init__.py
│       └── visualization.py   # Plotting utilities
├── examples/
│   ├── __init__.py
│   ├── simple_pendulum.py     # Pendulum control example
│   ├── cart_pole.py           # Cart-pole example
│   └── path_following.py      # Path following example
├── tests/
│   └── test_mpc.py
├── notebooks/
│   └── mpc_tutorial.ipynb     # Interactive tutorial
├── requirements.txt
└── README.md
```

## Why Model-Predictive Control?

As suggested by recent perspectives in AI research, model-based approaches can be more sample-efficient and interpretable than pure RL methods. MPC offers:

- **Explicit planning** with a known model
- **Constraint handling** built into the optimization
- **Interpretable decisions** based on predictions
- **Sample efficiency** by leveraging model knowledge

## License

MIT License