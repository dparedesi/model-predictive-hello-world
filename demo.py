#!/usr/bin/env python3
"""
Demo script to test all MPC examples.
Run this script to verify the installation and see all examples in action.

Usage:
    python demo.py              # Run all examples
    python demo.py --quick      # Run quick tests only
    python demo.py --example 1  # Run specific example (1, 2, or 3)
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

def check_dependencies():
    """Check if all required packages are installed."""
    print("=" * 60)
    print("CHECKING DEPENDENCIES")
    print("=" * 60)
    
    required_packages = {
        'numpy': 'NumPy',
        'scipy': 'SciPy',
        'matplotlib': 'Matplotlib',
        'cvxpy': 'CVXPY',
    }
    
    missing = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {name:20s} - OK")
        except ImportError:
            print(f"✗ {name:20s} - MISSING")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        return False
    
    print("\n✅ All dependencies installed!\n")
    return True


def test_imports():
    """Test that all modules can be imported."""
    print("=" * 60)
    print("TESTING IMPORTS")
    print("=" * 60)
    
    try:
        from src.mpc import MPCController, LinearWorldModel
        print("✓ src.mpc.MPCController")
        print("✓ src.mpc.LinearWorldModel")
        
        from src.mpc.world_model import NonlinearWorldModel
        print("✓ src.mpc.world_model.NonlinearWorldModel")
        
        from src.utils import plot_trajectory, plot_phase_portrait
        print("✓ src.utils visualization functions")
        
        from examples.simple_pendulum import PendulumMPC
        print("✓ examples.simple_pendulum.PendulumMPC")
        
        from examples.cart_pole import CartPoleMPC
        print("✓ examples.cart_pole.CartPoleMPC")
        
        from examples.path_following import PathFollowingMPC
        print("✓ examples.path_following.PathFollowingMPC")
        
        print("\n✅ All imports successful!\n")
        return True
    except Exception as e:
        print(f"\n❌ Import failed: {e}\n")
        return False


def run_example_1_pendulum(quick=False):
    """Run Example 1: Simple Pendulum."""
    print("=" * 60)
    print("EXAMPLE 1: SIMPLE PENDULUM")
    print("=" * 60)
    print("Stabilizing an inverted pendulum using MPC...")
    print()
    
    from examples.simple_pendulum import PendulumMPC
    
    steps = 100 if quick else 200
    initial_angle = np.pi/6 if quick else np.pi/3
    
    pendulum_mpc = PendulumMPC(horizon=20, dt=0.05)
    states, actions = pendulum_mpc.run_simulation(
        steps=steps,
        initial_angle=initial_angle
    )
    
    print(f"\n✅ Pendulum example completed!")
    print(f"   Final angle: {np.degrees(states[-1, 0]):.2f}°")
    print(f"   Final angular velocity: {states[-1, 1]:.3f} rad/s")
    return True


def run_example_2_cartpole(quick=False):
    """Run Example 2: Cart-Pole."""
    print("\n" + "=" * 60)
    print("EXAMPLE 2: CART-POLE")
    print("=" * 60)
    print("Balancing an inverted pendulum on a moving cart...")
    print()
    
    from examples.cart_pole import CartPoleMPC
    
    steps = 150 if quick else 300
    
    cart_pole_mpc = CartPoleMPC(horizon=30, dt=0.05)
    states, actions = cart_pole_mpc.run_simulation(
        steps=steps,
        initial_cart_pos=0.3,
        initial_pole_angle=0.15
    )
    
    print(f"\n✅ Cart-pole example completed!")
    print(f"   Final cart position: {states[-1, 0]:.3f} m")
    print(f"   Final pole angle: {np.degrees(states[-1, 2]):.2f}°")
    return True


def run_example_3_pathfollowing(quick=False):
    """Run Example 3: Path Following."""
    print("\n" + "=" * 60)
    print("EXAMPLE 3: PATH FOLLOWING")
    print("=" * 60)
    print("Robot navigation using MPC...")
    print()
    
    from examples.path_following import PathFollowingMPC
    
    mpc = PathFollowingMPC(horizon=15 if quick else 20, dt=0.1)
    
    # Quick test: just run circular path
    print("Running circular path following...")
    n_points = 30 if quick else 60
    circular_path = mpc.generate_circular_path(radius=3.0, n_points=n_points)
    states, actions = mpc.follow_path(circular_path)
    
    final_error = np.linalg.norm(states[-1, :2] - circular_path[-1, :2])
    
    if not quick:
        mpc.visualize_path_following(
            circular_path, states, actions,
            title="Circular Path Following Demo"
        )
    
    print(f"\n✅ Path following example completed!")
    print(f"   Final position error: {final_error:.3f} m")
    return True


def run_unit_tests():
    """Run pytest unit tests."""
    print("\n" + "=" * 60)
    print("RUNNING UNIT TESTS")
    print("=" * 60)
    
    try:
        import pytest
        result = pytest.main(['-v', 'tests/test_mpc.py'])
        
        if result == 0:
            print("\n✅ All unit tests passed!")
            return True
        else:
            print("\n⚠️  Some tests failed")
            return False
    except Exception as e:
        print(f"❌ Error running tests: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Demo script for MPC Hello World repository'
    )
    parser.add_argument(
        '--quick', 
        action='store_true',
        help='Run quick tests (fewer steps, faster)'
    )
    parser.add_argument(
        '--example',
        type=int,
        choices=[1, 2, 3],
        help='Run specific example only (1=pendulum, 2=cart-pole, 3=path-following)'
    )
    parser.add_argument(
        '--no-tests',
        action='store_true',
        help='Skip unit tests'
    )
    parser.add_argument(
        '--tests-only',
        action='store_true',
        help='Run unit tests only'
    )
    
    args = parser.parse_args()
    
    print("\n" + "🚀 " * 20)
    print("MODEL PREDICTIVE CONTROL - DEMO")
    print("🚀 " * 20 + "\n")
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Test imports
    if not test_imports():
        sys.exit(1)
    
    # Run unit tests if requested
    if args.tests_only:
        success = run_unit_tests()
        plt.show()
        sys.exit(0 if success else 1)
    
    # Run examples
    try:
        if args.example == 1 or args.example is None:
            run_example_1_pendulum(quick=args.quick)
        
        if args.example == 2 or args.example is None:
            run_example_2_cartpole(quick=args.quick)
        
        if args.example == 3 or args.example is None:
            run_example_3_pathfollowing(quick=args.quick)
        
        # Run unit tests unless skipped
        if not args.no_tests and args.example is None:
            run_unit_tests()
        
        # Show all plots
        print("\n" + "=" * 60)
        print("DISPLAYING PLOTS")
        print("=" * 60)
        print("Close the plot windows to exit...")
        plt.show()
        
        print("\n" + "🎉 " * 20)
        print("ALL DEMOS COMPLETED SUCCESSFULLY!")
        print("🎉 " * 20 + "\n")
        
        print("Next steps:")
        print("  • Explore the Jupyter notebook: jupyter notebook notebooks/mpc_tutorial.ipynb")
        print("  • Modify examples in examples/ directory")
        print("  • Read the code in src/mpc/")
        print()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
