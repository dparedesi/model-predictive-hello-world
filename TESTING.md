# Testing Guide

## How to Test the Repository

This guide shows you exactly which files to run and in what order.

## 🚀 Recommended: Start Here

### 1. First Time Setup
```bash
# Install dependencies (only needed once)
pip install -r requirements.txt
```

### 2. Run the Main Demo
```bash
python demo.py
```

**This is the easiest way to test everything!** It will:
- ✅ Check all dependencies
- ✅ Test imports
- ✅ Run all 3 examples
- ✅ Run unit tests
- ✅ Show you visualizations

### 3. If That Works...
You're all set! The repository is working correctly.

---

## 📋 Testing Checklist

Run these commands in order:

```bash
# ✅ Step 1: Check dependencies
python demo.py --tests-only

# ✅ Step 2: Quick functionality test  
python demo.py --quick

# ✅ Step 3: Run full demo
python demo.py

# ✅ Step 4: Try individual examples
python examples/simple_pendulum.py
python examples/cart_pole.py
python examples/path_following.py

# ✅ Step 5: Try the interactive tutorial
jupyter notebook notebooks/mpc_tutorial.ipynb
```

---

## 🎯 Individual File Testing

### Core Library Tests

**Test the MPC controller:**
```bash
pytest tests/test_mpc.py -v
```

**Test imports:**
```bash
python -c "from src.mpc import MPCController, LinearWorldModel; print('✓ Imports work!')"
```

### Example Scripts

**Pendulum (simplest, ~30 seconds):**
```bash
python examples/simple_pendulum.py
```
Expected: 3 plots showing pendulum stabilization

**Cart-Pole (~45 seconds):**
```bash
python examples/cart_pole.py
```
Expected: Multiple plots for basic control and disturbance rejection

**Path Following (~60 seconds):**
```bash
python examples/path_following.py
```
Expected: 3 sets of plots for different path types

---

## 🔍 What to Expect

### Demo Script Output
```
==================================================
CHECKING DEPENDENCIES
==================================================
✓ NumPy               - OK
✓ SciPy               - OK
✓ Matplotlib          - OK
✓ CVXPY               - OK

✅ All dependencies installed!

==================================================
TESTING IMPORTS
==================================================
✓ src.mpc.MPCController
✓ src.mpc.LinearWorldModel
...
✅ All imports successful!

==================================================
EXAMPLE 1: SIMPLE PENDULUM
==================================================
Starting pendulum control simulation...
Initial angle: 60.0 degrees
Target: upright position (0 degrees)
Target reached at step 86

✅ Pendulum example completed!
   Final angle: 0.01°
   Final angular velocity: 0.001 rad/s
...
```

### Visual Output
Each example will show matplotlib windows with:
- State trajectories over time
- Control actions
- Phase portraits
- Error metrics

---

## ⚡ Quick Commands Cheat Sheet

```bash
# Full demo (recommended first run)
python demo.py

# Quick test (faster, for development)
python demo.py --quick

# Test only one example
python demo.py --example 1    # Pendulum
python demo.py --example 2    # Cart-pole  
python demo.py --example 3    # Path following

# Unit tests only
python demo.py --tests-only

# Skip unit tests (only run examples)
python demo.py --no-tests

# Individual examples
python examples/simple_pendulum.py
python examples/cart_pole.py
python examples/path_following.py

# Run unit tests directly
pytest tests/test_mpc.py -v

# Interactive tutorial
jupyter notebook notebooks/mpc_tutorial.ipynb
```

---

## 🐛 Troubleshooting

### If `demo.py` fails at dependency check:
```bash
pip install -r requirements.txt
```

### If imports fail:
Make sure you're in the project root:
```bash
cd model-predictive-hello-world
python demo.py
```

### If CVXPY solver fails:
The MPC optimization might fail. This can happen if:
- Initial state is too far from target
- Constraints are too tight
- Horizon is too short

Try the quick demo first:
```bash
python demo.py --quick
```

### If no plots show:
Check your matplotlib backend:
```python
import matplotlib
print(matplotlib.get_backend())
```

---

## ✅ Success Criteria

**You'll know it's working when:**

1. ✅ `demo.py` runs without errors
2. ✅ All 3 examples complete successfully  
3. ✅ Plots are displayed
4. ✅ Final states are close to targets (< 0.1 error)
5. ✅ Unit tests pass

**Example success output:**
```
✅ Pendulum example completed!
   Final angle: 0.01°
   
✅ Cart-pole example completed!
   Final cart position: 0.002 m
   Final pole angle: 0.05°
   
✅ Path following example completed!
   Final position error: 0.045 m

🎉 🎉 🎉 🎉 🎉 🎉 🎉 🎉 🎉 🎉 
ALL DEMOS COMPLETED SUCCESSFULLY!
🎉 🎉 🎉 🎉 🎉 🎉 🎉 🎉 🎉 🎉
```

---

## 📊 Performance Benchmarks

On a modern laptop, you should see:

| Example | Runtime (normal) | Runtime (--quick) |
|---------|-----------------|-------------------|
| Pendulum | ~20-30s | ~10s |
| Cart-pole | ~30-45s | ~15s |
| Path Following | ~45-60s | ~20s |
| **Total** | **~2-3 min** | **~1 min** |

Slower performance might indicate:
- Older hardware (normal)
- Suboptimal CVXPY solver installation
- Very long horizons or many simulation steps

---

## 🎓 Learning Path

**For beginners:**
1. Run `python demo.py --quick` to see it work
2. Open `QUICKSTART.md` for explanations
3. Run `jupyter notebook notebooks/mpc_tutorial.ipynb`
4. Modify tutorial parameters and re-run cells

**For developers:**
1. Run `python demo.py` to verify setup
2. Read through `src/mpc/controller.py`
3. Study `examples/simple_pendulum.py`
4. Create your own system by subclassing `WorldModel`

**For researchers:**
1. Review the optimization formulation in `controller.py`
2. Examine linearization in `world_model.py`
3. Modify cost matrices and constraints
4. Compare with other control methods in the tutorial

---

## 📝 File Execution Order (if running manually)

```
1. tests/test_mpc.py          # Unit tests (pytest)
2. examples/simple_pendulum.py # Simplest example
3. examples/cart_pole.py       # More complex
4. examples/path_following.py  # Most complex
5. notebooks/mpc_tutorial.ipynb # Interactive learning
```

Or just run: `python demo.py` 🚀
