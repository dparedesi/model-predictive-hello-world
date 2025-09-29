"""Simple pendulum control using MPC."""

import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mpc import MPCController
from src.mpc.world_model import NonlinearWorldModel
from src.utils import plot_trajectory, plot_phase_portrait, animate_pendulum


class PendulumModel(NonlinearWorldModel):
    """Nonlinear pendulum dynamics model."""
    
    def __init__(self, mass: float = 1.0, length: float = 1.0, 
                 damping: float = 0.1, dt: float = 0.05):
        super().__init__(state_dim=2, action_dim=1, dt=dt)
        self.m = mass
        self.L = length
        self.b = damping
        self.g = 9.81
    
    def dynamics(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """
        Pendulum dynamics: [theta, theta_dot]
        tau = action (torque)
        """
        theta, theta_dot = state
        tau = action[0]
        
        # Equation of motion
        theta_ddot = (-self.b * theta_dot - self.m * self.g * self.L * np.sin(theta) + tau) / (self.m * self.L**2)
        
        return np.array([theta_dot, theta_ddot])


class PendulumMPC:
    """MPC controller for pendulum stabilization."""
    
    def __init__(self, horizon: int = 20, dt: float = 0.05):
        self.dt = dt
        self.horizon = horizon
        
        # Create pendulum model
        self.pendulum = PendulumModel(dt=dt)
        
        # Cost matrices (penalize angle and angular velocity)
        Q = np.diag([10.0, 1.0])  # State cost
        R = np.array([[0.1]])      # Action cost
        
        # Constraints
        state_constraints = (np.array([-np.pi, -10]), np.array([np.pi, 10]))
        action_constraints = (np.array([-5.0]), np.array([5.0]))
        
        # Create MPC controller
        self.controller = MPCController(
            world_model=self.pendulum,
            horizon=horizon,
            Q=Q,
            R=R,
            state_constraints=state_constraints,
            action_constraints=action_constraints
        )
    
    def run_simulation(self, steps: int = 200, initial_angle: float = np.pi/4):
        """Run pendulum stabilization simulation."""
        # Initial state (pendulum at angle, at rest)
        initial_state = np.array([initial_angle, 0.0])
        
        # Target: upright position
        target_state = np.array([0.0, 0.0])
        
        print(f"Starting pendulum control simulation...")
        print(f"Initial angle: {np.degrees(initial_angle):.1f} degrees")
        print(f"Target: upright position (0 degrees)")
        
        # Run simulation
        states, actions = self.controller.simulate_trajectory(
            initial_state, target_state, steps
        )
        
        # Visualize results
        import matplotlib.pyplot as plt
        
        # Plot trajectories
        fig1 = plot_trajectory(
            states, actions, target_state,
            state_labels=['Angle (rad)', 'Angular Velocity (rad/s)'],
            action_labels=['Torque (Nm)']
        )
        plt.suptitle('Pendulum Control with MPC')
        
        # Plot phase portrait
        fig2 = plot_phase_portrait(
            states,
            x_label='Angle (rad)',
            y_label='Angular Velocity (rad/s)'
        )
        
        # Animate pendulum (optional)
        # anim = animate_pendulum(states, dt=self.dt)
        
        plt.show()
        
        return states, actions


if __name__ == "__main__":
    # Create and run pendulum MPC
    pendulum_mpc = PendulumMPC(horizon=20, dt=0.05)
    states, actions = pendulum_mpc.run_simulation(steps=200, initial_angle=np.pi/3)
    
    # Print final state
    print(f"\nFinal angle: {np.degrees(states[-1, 0]):.2f} degrees")
    print(f"Final angular velocity: {states[-1, 1]:.2f} rad/s")