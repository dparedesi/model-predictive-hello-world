# Quick Start Guide

## Getting Started in 3 Steps

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- `numpy` - Numerical computing
- `scipy` - Scientific computing
- `matplotlib` - Plotting and visualization
- `cvxpy` - Convex optimization (the MPC solver)
- `jupyter` - Interactive notebooks
- `pytest` - Testing framework

### Step 2: Run the Demo

```bash
python demo.py
```

This will:
1. ✅ Check all dependencies are installed
2. ✅ Test all imports work correctly
3. ✅ Run all three examples with visualizations
4. ✅ Run unit tests to verify correctness

**Quick test (faster):**
```bash
python demo.py --quick
```

### Step 3: Explore!

Choose your path:

#### 🎮 Interactive Learning
```bash
jupyter notebook notebooks/mpc_tutorial.ipynb
```
- Step-by-step tutorial with explanations
- Modify parameters and see results instantly
- Learn MPC concepts interactively

#### 🔬 Run Individual Examples
```bash
# Pendulum stabilization
python examples/simple_pendulum.py

# Cart-pole balancing  
python examples/cart_pole.py

# Robot path following
python examples/path_following.py
```

#### 🧪 Run Tests Only
```bash
python demo.py --tests-only
# Or directly with pytest
pytest tests/test_mpc.py -v
```

## What Each Example Does

### 1. Simple Pendulum (`simple_pendulum.py`)
- **Goal**: Balance an inverted pendulum upright
- **Physics**: Nonlinear dynamics with gravity and damping
- **Controls**: Torque applied to the pendulum
- **Visualizations**: 
  - Angle and angular velocity over time
  - Phase portrait
  - Applied torque

**Key learning**: Nonlinear MPC with constraints

### 2. Cart-Pole (`cart_pole.py`)
- **Goal**: Balance a pole on a moving cart
- **Physics**: Coupled cart and pendulum dynamics
- **Controls**: Force applied to the cart
- **Features**:
  - Basic stabilization
  - Disturbance rejection test
- **Visualizations**:
  - Cart position and velocity
  - Pole angle and angular velocity
  - Multiple phase portraits

**Key learning**: Multi-state system control and robustness

### 3. Path Following (`path_following.py`)
- **Goal**: Make a robot follow different paths
- **Physics**: Differential drive kinematics
- **Controls**: Linear and angular velocity
- **Paths**:
  - Circular trajectory
  - Figure-eight pattern
  - Multi-waypoint navigation
- **Visualizations**:
  - 2D path with heading indicators
  - Tracking error over time
  - Control inputs

**Key learning**: Trajectory tracking and path planning

## Troubleshooting

### Import Errors
If you get import errors, make sure you're in the project root directory:
```bash
cd model-predictive-hello-world
python demo.py
```

### CVXPY Installation Issues
If CVXPY fails to install:
```bash
# On macOS
brew install suite-sparse
pip install cvxpy

# On Ubuntu/Debian
sudo apt-get install libsuitesparse-dev
pip install cvxpy

# Or use conda
conda install -c conda-forge cvxpy
```

### "No module named 'src'" Error
Make sure Python can find the modules:
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python demo.py
```

Or run from project root using:
```bash
python -m examples.simple_pendulum
```

### Plots Don't Show
If running in a remote environment or headless system:
```python
# Add this at the end of scripts
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
plt.savefig('output.png')  # Save instead of show
```

## Performance Tips

### Faster Computation
- Reduce horizon length (e.g., 10 instead of 30)
- Reduce simulation steps
- Use the `--quick` flag: `python demo.py --quick`

### Better Control
- Increase horizon length for better planning
- Tune Q and R matrices in cost function
- Adjust constraints based on your system

### Debugging
Run individual tests:
```bash
pytest tests/test_mpc.py::TestMPCController::test_mpc_planning -v
```

Enable verbose output in examples:
```python
controller = MPCController(..., verbose=True)  # If implemented
```

## Next Steps

1. **Learn the theory**: Open `notebooks/mpc_tutorial.ipynb`
2. **Understand the code**: Read through `src/mpc/controller.py`
3. **Modify examples**: Change parameters, initial conditions
4. **Create your own**: Use the framework for your own systems
5. **Compare methods**: See MPC vs PID vs other controllers

## Common Questions

**Q: How do I change the initial conditions?**
```python
pendulum_mpc = PendulumMPC(horizon=20, dt=0.05)
states, actions = pendulum_mpc.run_simulation(
    steps=200,
    initial_angle=np.pi/2  # Start at 90 degrees
)
```

**Q: How do I tune the controller?**
Modify Q and R matrices:
```python
Q = np.diag([100.0, 1.0])  # Higher = penalize state error more
R = np.array([[0.01]])      # Lower = allow more control effort
```

**Q: How do I add constraints?**
```python
state_constraints = (lower_bounds, upper_bounds)
action_constraints = (min_action, max_action)

controller = MPCController(
    ...,
    state_constraints=state_constraints,
    action_constraints=action_constraints
)
```

**Q: Can I use this for my own system?**
Yes! Create your own WorldModel:
```python
from src.mpc.world_model import NonlinearWorldModel

class MySystem(NonlinearWorldModel):
    def dynamics(self, state, action):
        # Define your system's dynamics
        return state_derivative
```

## Resources

- **Code**: All source code is in `src/` and `examples/`
- **Tests**: Unit tests in `tests/` show usage patterns
- **Tutorial**: Interactive learning in `notebooks/`
- **Documentation**: Docstrings in all classes and functions

Happy controlling! 🚀
