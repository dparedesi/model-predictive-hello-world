"""Path following for a mobile robot using MPC."""

import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mpc import MPCController
from src.mpc.world_model import NonlinearWorldModel
from src.utils import plot_trajectory
import matplotlib.pyplot as plt


class DifferentialDriveModel(NonlinearWorldModel):
    """Differential drive robot model (like a typical wheeled robot)."""
    
    def __init__(self, wheelbase: float = 0.5, dt: float = 0.1):
        super().__init__(state_dim=3, action_dim=2, dt=dt)
        self.L = wheelbase  # Distance between wheels
    
    def dynamics(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """
        Robot dynamics: [x, y, theta]
        x, y: position in 2D plane
        theta: heading angle
        v: linear velocity (control input)
        omega: angular velocity (control input)
        """
        x, y, theta = state
        v, omega = action  # linear and angular velocity
        
        # Differential drive kinematics
        x_dot = v * np.cos(theta)
        y_dot = v * np.sin(theta)
        theta_dot = omega
        
        return np.array([x_dot, y_dot, theta_dot])


class PathFollowingMPC:
    """MPC controller for robot path following."""
    
    def __init__(self, horizon: int = 20, dt: float = 0.1):
        self.dt = dt
        self.horizon = horizon
        
        # Create robot model
        self.robot = DifferentialDriveModel(dt=dt)
        
        # Cost matrices
        # Heavily penalize position error, less for heading
        Q = np.diag([10.0, 10.0, 1.0])  # [x, y, theta]
        R = np.diag([0.1, 0.5])  # [v, omega] - penalize turning more
        
        # Constraints
        # Position: ±10m, heading: full rotation
        # Linear velocity: 0-2 m/s, angular velocity: ±2 rad/s
        state_constraints = (
            np.array([-10.0, -10.0, -2*np.pi]),
            np.array([10.0, 10.0, 2*np.pi])
        )
        action_constraints = (
            np.array([0.0, -2.0]),  # Can't go backwards
            np.array([2.0, 2.0])
        )
        
        # Create MPC controller
        self.controller = MPCController(
            world_model=self.robot,
            horizon=horizon,
            Q=Q,
            R=R,
            state_constraints=state_constraints,
            action_constraints=action_constraints
        )
    
    def generate_circular_path(self, radius: float = 3.0, n_points: int = 50):
        """Generate a circular reference path."""
        angles = np.linspace(0, 2*np.pi, n_points)
        path = np.zeros((n_points, 3))
        path[:, 0] = radius * np.cos(angles)  # x
        path[:, 1] = radius * np.sin(angles)  # y
        path[:, 2] = angles + np.pi/2  # theta (tangent to circle)
        return path
    
    def generate_figure_eight_path(self, scale: float = 2.0, n_points: int = 100):
        """Generate a figure-eight reference path."""
        t = np.linspace(0, 2*np.pi, n_points)
        path = np.zeros((n_points, 3))
        path[:, 0] = scale * np.sin(t)  # x
        path[:, 1] = scale * np.sin(t) * np.cos(t)  # y (lemniscate)
        
        # Calculate heading from path derivatives
        dx = scale * np.cos(t)
        dy = scale * (np.cos(2*t))
        path[:, 2] = np.arctan2(dy, dx)
        
        return path
    
    def generate_straight_line_path(self, start: np.ndarray, end: np.ndarray, 
                                    n_points: int = 30):
        """Generate a straight line path."""
        path = np.zeros((n_points, 3))
        path[:, 0] = np.linspace(start[0], end[0], n_points)
        path[:, 1] = np.linspace(start[1], end[1], n_points)
        
        # Heading points from start to end
        angle = np.arctan2(end[1] - start[1], end[0] - start[0])
        path[:, 2] = angle
        
        return path
    
    def follow_path(self, reference_path: np.ndarray, 
                   initial_state: np.ndarray = None):
        """Follow a reference path using MPC."""
        if initial_state is None:
            initial_state = reference_path[0]
        
        n_waypoints = len(reference_path)
        states = np.zeros((n_waypoints, 3))
        actions = np.zeros((n_waypoints - 1, 2))
        
        states[0] = initial_state
        current_state = initial_state
        
        print(f"Following path with {n_waypoints} waypoints...")
        
        for i in range(n_waypoints - 1):
            # Current target waypoint
            target_state = reference_path[i]
            
            # Get MPC action
            action = self.controller.plan(current_state, target_state)
            actions[i] = action
            
            # Apply action and get next state
            next_state = self.robot.predict(current_state, action)
            states[i + 1] = next_state
            current_state = next_state
            
            # Print progress
            if (i + 1) % 10 == 0:
                error = np.linalg.norm(current_state[:2] - target_state[:2])
                print(f"  Step {i+1}/{n_waypoints-1}, position error: {error:.3f}m")
        
        return states, actions
    
    def visualize_path_following(self, reference_path: np.ndarray, 
                                actual_states: np.ndarray, 
                                actions: np.ndarray,
                                title: str = "Path Following with MPC"):
        """Visualize the path following results."""
        fig = plt.figure(figsize=(15, 5))
        
        # Plot 1: 2D path visualization
        ax1 = fig.add_subplot(131)
        ax1.plot(reference_path[:, 0], reference_path[:, 1], 
                'r--', linewidth=2, label='Reference Path')
        ax1.plot(actual_states[:, 0], actual_states[:, 1], 
                'b-', linewidth=2, label='Actual Path')
        ax1.plot(actual_states[0, 0], actual_states[0, 1], 
                'go', markersize=10, label='Start')
        ax1.plot(actual_states[-1, 0], actual_states[-1, 1], 
                'ro', markersize=10, label='End')
        
        # Add arrows to show heading at intervals
        n_arrows = min(10, len(actual_states) // 5)
        arrow_indices = np.linspace(0, len(actual_states) - 1, n_arrows, dtype=int)
        for idx in arrow_indices:
            x, y, theta = actual_states[idx]
            dx = 0.3 * np.cos(theta)
            dy = 0.3 * np.sin(theta)
            ax1.arrow(x, y, dx, dy, head_width=0.2, head_length=0.15, 
                     fc='blue', ec='blue', alpha=0.6)
        
        ax1.set_xlabel('X Position (m)')
        ax1.set_ylabel('Y Position (m)')
        ax1.set_title('Path Following')
        ax1.axis('equal')
        ax1.grid(True)
        ax1.legend()
        
        # Plot 2: Tracking error over time
        ax2 = fig.add_subplot(132)
        position_errors = np.linalg.norm(
            actual_states[:len(reference_path), :2] - reference_path[:, :2], 
            axis=1
        )
        ax2.plot(position_errors, 'b-', linewidth=2)
        ax2.set_xlabel('Waypoint Index')
        ax2.set_ylabel('Position Error (m)')
        ax2.set_title('Tracking Error')
        ax2.grid(True)
        
        # Plot 3: Control inputs
        ax3 = fig.add_subplot(133)
        time = np.arange(len(actions))
        ax3.plot(time, actions[:, 0], 'g-', linewidth=2, label='Linear Velocity (m/s)')
        ax3.plot(time, actions[:, 1], 'orange', linewidth=2, label='Angular Velocity (rad/s)')
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Control Input')
        ax3.set_title('Control Actions')
        ax3.grid(True)
        ax3.legend()
        
        plt.suptitle(title)
        plt.tight_layout()
        return fig


def run_all_examples():
    """Run all path following examples."""
    mpc = PathFollowingMPC(horizon=20, dt=0.1)
    
    # Example 1: Circular path
    print("\n=== Example 1: Circular Path ===")
    circular_path = mpc.generate_circular_path(radius=3.0, n_points=60)
    states1, actions1 = mpc.follow_path(circular_path)
    
    final_error = np.linalg.norm(states1[-1, :2] - circular_path[-1, :2])
    print(f"Final position error: {final_error:.3f}m")
    
    mpc.visualize_path_following(
        circular_path, states1, actions1,
        title="Circular Path Following with MPC"
    )
    
    # Example 2: Figure-eight path
    print("\n=== Example 2: Figure-Eight Path ===")
    figure_eight_path = mpc.generate_figure_eight_path(scale=2.5, n_points=100)
    states2, actions2 = mpc.follow_path(figure_eight_path)
    
    final_error = np.linalg.norm(states2[-1, :2] - figure_eight_path[-1, :2])
    print(f"Final position error: {final_error:.3f}m")
    
    mpc.visualize_path_following(
        figure_eight_path, states2, actions2,
        title="Figure-Eight Path Following with MPC"
    )
    
    # Example 3: Multi-segment path (waypoint navigation)
    print("\n=== Example 3: Multi-Waypoint Navigation ===")
    waypoints = [
        np.array([0, 0, 0]),
        np.array([3, 0, 0]),
        np.array([3, 3, np.pi/2]),
        np.array([0, 3, np.pi]),
        np.array([0, 0, -np.pi/2])
    ]
    
    # Create path segments
    multi_path = []
    for i in range(len(waypoints) - 1):
        segment = mpc.generate_straight_line_path(
            waypoints[i][:2], waypoints[i+1][:2], n_points=15
        )
        multi_path.append(segment)
    
    multi_path = np.vstack(multi_path)
    states3, actions3 = mpc.follow_path(multi_path)
    
    final_error = np.linalg.norm(states3[-1, :2] - multi_path[-1, :2])
    print(f"Final position error: {final_error:.3f}m")
    
    mpc.visualize_path_following(
        multi_path, states3, actions3,
        title="Multi-Waypoint Navigation with MPC"
    )
    
    plt.show()


if __name__ == "__main__":
    run_all_examples()
