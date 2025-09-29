"""Cart-pole balancing using MPC."""

import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mpc import MPCController
from src.mpc.world_model import NonlinearWorldModel
from src.utils import plot_trajectory, plot_phase_portrait


class CartPoleModel(NonlinearWorldModel):
    """Nonlinear cart-pole dynamics model."""
    
    def __init__(self, cart_mass: float = 1.0, pole_mass: float = 0.1,
                 pole_length: float = 1.0, friction: float = 0.1, dt: float = 0.05):
        super().__init__(state_dim=4, action_dim=1, dt=dt)
        self.mc = cart_mass
        self.mp = pole_mass
        self.L = pole_length
        self.mu = friction
        self.g = 9.81
    
    def dynamics(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """
        Cart-pole dynamics: [x, x_dot, theta, theta_dot]
        x: cart position
        theta: pole angle from vertical (0 = upright)
        F: force applied to cart
        """
        x, x_dot, theta, theta_dot = state
        F = action[0]
        
        # Total mass
        m_total = self.mc + self.mp
        
        # Pole moment of inertia (point mass approximation)
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        
        # Nonlinear dynamics equations
        temp = (F + self.mp * self.L * theta_dot**2 * sin_theta - self.mu * x_dot) / m_total
        
        # Pole angular acceleration
        theta_ddot = (self.g * sin_theta - cos_theta * temp) / (
            self.L * (4/3 - self.mp * cos_theta**2 / m_total)
        )
        
        # Cart acceleration
        x_ddot = temp - self.mp * self.L * theta_ddot * cos_theta / m_total
        
        return np.array([x_dot, x_ddot, theta_dot, theta_ddot])


class CartPoleMPC:
    """MPC controller for cart-pole stabilization."""
    
    def __init__(self, horizon: int = 30, dt: float = 0.05):
        self.dt = dt
        self.horizon = horizon
        
        # Create cart-pole model
        self.cart_pole = CartPoleModel(dt=dt)
        
        # Cost matrices
        # Heavily penalize pole angle and cart position, less for velocities
        Q = np.diag([1.0, 0.1, 10.0, 0.5])  # [x, x_dot, theta, theta_dot]
        R = np.array([[0.01]])  # Control effort
        
        # Constraints
        # Cart position: ±2.4m, velocity: ±5 m/s
        # Pole angle: ±30°, angular velocity: ±10 rad/s
        # Force: ±10 N
        state_constraints = (
            np.array([-2.4, -5.0, -np.pi/6, -10.0]),
            np.array([2.4, 5.0, np.pi/6, 10.0])
        )
        action_constraints = (np.array([-10.0]), np.array([10.0]))
        
        # Create MPC controller
        self.controller = MPCController(
            world_model=self.cart_pole,
            horizon=horizon,
            Q=Q,
            R=R,
            state_constraints=state_constraints,
            action_constraints=action_constraints
        )
    
    def run_simulation(self, steps: int = 300, 
                      initial_cart_pos: float = 0.0,
                      initial_pole_angle: float = 0.2):
        """Run cart-pole balancing simulation."""
        # Initial state: [x, x_dot, theta, theta_dot]
        initial_state = np.array([initial_cart_pos, 0.0, initial_pole_angle, 0.0])
        
        # Target: cart at origin, pole upright
        target_state = np.array([0.0, 0.0, 0.0, 0.0])
        
        print(f"Starting cart-pole control simulation...")
        print(f"Initial cart position: {initial_cart_pos:.2f} m")
        print(f"Initial pole angle: {np.degrees(initial_pole_angle):.1f} degrees")
        print(f"Target: cart at origin, pole upright")
        
        # Run simulation
        states, actions = self.controller.simulate_trajectory(
            initial_state, target_state, steps
        )
        
        # Visualize results
        import matplotlib.pyplot as plt
        
        # Plot trajectories
        fig1 = plot_trajectory(
            states, actions, target_state,
            state_labels=['Cart Position (m)', 'Cart Velocity (m/s)', 
                         'Pole Angle (rad)', 'Pole Angular Velocity (rad/s)'],
            action_labels=['Force (N)']
        )
        plt.suptitle('Cart-Pole Control with MPC')
        
        # Plot cart position vs pole angle phase portrait
        fig2 = plot_phase_portrait(
            states,
            x_idx=0, y_idx=2,
            x_label='Cart Position (m)',
            y_label='Pole Angle (rad)'
        )
        
        # Plot pole angle vs angular velocity phase portrait
        fig3 = plot_phase_portrait(
            states,
            x_idx=2, y_idx=3,
            x_label='Pole Angle (rad)',
            y_label='Pole Angular Velocity (rad/s)'
        )
        
        plt.show()
        
        return states, actions
    
    def run_disturbance_rejection(self, steps: int = 400):
        """Test robustness to disturbances."""
        import matplotlib.pyplot as plt
        
        initial_state = np.array([0.0, 0.0, 0.05, 0.0])
        target_state = np.array([0.0, 0.0, 0.0, 0.0])
        
        states = np.zeros((steps + 1, 4))
        actions = np.zeros((steps, 1))
        states[0] = initial_state
        current_state = initial_state
        
        print("Running disturbance rejection test...")
        
        for t in range(steps):
            # Get MPC action
            action = self.controller.plan(current_state, target_state)
            actions[t] = action
            
            # Apply disturbance at specific time steps
            disturbance = 0.0
            if t == 100:  # Push cart right
                disturbance = 5.0
                print(f"Applying disturbance at step {t}: +5N impulse")
            elif t == 200:  # Push cart left
                disturbance = -5.0
                print(f"Applying disturbance at step {t}: -5N impulse")
            
            # Apply action with disturbance
            perturbed_action = action + np.array([disturbance])
            next_state = self.cart_pole.predict(current_state, perturbed_action)
            states[t + 1] = next_state
            current_state = next_state
        
        # Plot results
        fig = plot_trajectory(
            states, actions, target_state,
            state_labels=['Cart Position (m)', 'Cart Velocity (m/s)', 
                         'Pole Angle (rad)', 'Pole Angular Velocity (rad/s)'],
            action_labels=['Force (N)']
        )
        plt.suptitle('Cart-Pole Disturbance Rejection with MPC')
        
        # Add markers for disturbance times
        for ax in fig.axes[:4]:
            ax.axvline(x=100, color='red', linestyle=':', alpha=0.5, label='Disturbance')
            ax.axvline(x=200, color='red', linestyle=':', alpha=0.5)
        
        plt.show()
        
        return states, actions


if __name__ == "__main__":
    # Create cart-pole MPC
    cart_pole_mpc = CartPoleMPC(horizon=30, dt=0.05)
    
    # Run basic stabilization
    print("\n=== Basic Stabilization ===")
    states, actions = cart_pole_mpc.run_simulation(
        steps=300,
        initial_cart_pos=0.5,
        initial_pole_angle=0.2
    )
    
    # Print final state
    print(f"\nFinal cart position: {states[-1, 0]:.3f} m")
    print(f"Final pole angle: {np.degrees(states[-1, 2]):.2f} degrees")
    
    # Run disturbance rejection test
    print("\n=== Disturbance Rejection Test ===")
    cart_pole_mpc.run_disturbance_rejection(steps=400)
