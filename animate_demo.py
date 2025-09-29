#!/usr/bin/env python3
"""
Animated demonstrations of MPC controllers.

This script runs the three examples with animated visualizations
so you can see the systems in motion, not just static plots.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import sys

from examples.simple_pendulum import PendulumMPC
from examples.cart_pole import CartPoleMPC
from examples.path_following import PathFollowingMPC


def animate_pendulum_demo():
    """Animate the simple pendulum example."""
    print("\n" + "="*60)
    print("ANIMATING PENDULUM STABILIZATION")
    print("="*60)
    print("Watch the pendulum swing up to vertical position...")
    
    # Create controller
    mpc = PendulumMPC(horizon=20, dt=0.05)
    
    # Initial state: 60 degrees, at rest
    initial_state = np.array([np.deg2rad(60), 0.0])
    target_state = np.array([0.0, 0.0])
    
    # Run simulation using the controller
    states, actions = mpc.controller.simulate_trajectory(
        initial_state, target_state, steps=150
    )
    
    # Create animation
    L = 1.0  # Pendulum length
    dt = 0.05
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Animation
    ax1.set_xlim(-1.5 * L, 1.5 * L)
    ax1.set_ylim(-1.5 * L, 1.5 * L)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('Pendulum Animation')
    ax1.axhline(y=0, color='k', linewidth=0.5)
    ax1.axvline(x=0, color='k', linewidth=0.5)
    
    # Pendulum elements
    pendulum_line, = ax1.plot([], [], 'o-', lw=3, color='blue', markersize=12)
    trace_line, = ax1.plot([], [], '-', lw=1, alpha=0.5, color='red')
    time_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, fontsize=12)
    angle_text = ax1.text(0.02, 0.88, '', transform=ax1.transAxes, fontsize=10)
    
    # Target indicator
    ax1.plot([0, 0], [0, L], 'g--', alpha=0.5, linewidth=2, label='Target')
    ax1.legend(loc='upper right')
    
    # Right: Real-time plots
    ax2_angle = ax2
    ax2_torque = ax2.twinx()
    
    angle_line, = ax2_angle.plot([], [], 'b-', linewidth=2, label='Angle (deg)')
    torque_line, = ax2_torque.plot([], [], 'r-', linewidth=2, label='Torque (Nm)')
    
    ax2_angle.set_xlabel('Time (s)')
    ax2_angle.set_ylabel('Angle (degrees)', color='b')
    ax2_torque.set_ylabel('Torque (Nm)', color='r')
    ax2_angle.tick_params(axis='y', labelcolor='b')
    ax2_torque.tick_params(axis='y', labelcolor='r')
    ax2_angle.grid(True, alpha=0.3)
    ax2_angle.set_title('State and Control')
    
    ax2_angle.legend(loc='upper left')
    ax2_torque.legend(loc='upper right')
    
    trace_x, trace_y = [], []
    time_data, angle_data, torque_data = [], [], []
    
    def init():
        pendulum_line.set_data([], [])
        trace_line.set_data([], [])
        angle_line.set_data([], [])
        torque_line.set_data([], [])
        time_text.set_text('')
        angle_text.set_text('')
        return pendulum_line, trace_line, angle_line, torque_line, time_text, angle_text
    
    def animate(i):
        # Pendulum position
        theta = states[i, 0]
        x = [0, L * np.sin(theta)]
        y = [0, -L * np.cos(theta)]
        pendulum_line.set_data(x, y)
        
        # Trace
        trace_x.append(x[1])
        trace_y.append(y[1])
        if len(trace_x) > 30:
            trace_x.pop(0)
            trace_y.pop(0)
        trace_line.set_data(trace_x, trace_y)
        
        # Update texts
        time_text.set_text(f'Time: {i * dt:.2f}s')
        angle_text.set_text(f'Angle: {np.rad2deg(theta):.1f}°')
        
        # Update plots
        time_data.append(i * dt)
        angle_data.append(np.rad2deg(theta))
        if i < len(actions):
            torque_data.append(actions[i, 0])
        
        angle_line.set_data(time_data, angle_data)
        torque_line.set_data(time_data[:len(torque_data)], torque_data)
        
        # Adjust limits
        ax2_angle.set_xlim(0, max(time_data) + 0.5)
        ax2_angle.set_ylim(min(angle_data) - 5, max(angle_data) + 5)
        if torque_data:
            ax2_torque.set_ylim(min(torque_data) - 0.5, max(torque_data) + 0.5)
        
        return pendulum_line, trace_line, angle_line, torque_line, time_text, angle_text
    
    print("Creating animation... (this may take a moment)")
    anim = FuncAnimation(fig, animate, init_func=init,
                        frames=len(states), interval=dt * 1000,
                        blit=True, repeat=True)
    
    plt.tight_layout()
    print("✓ Animation ready! Close the window to continue.")
    plt.show()


def animate_cart_pole_demo():
    """Animate the cart-pole balancing example."""
    print("\n" + "="*60)
    print("ANIMATING CART-POLE BALANCING")
    print("="*60)
    print("Watch the cart balance the pole and return to origin...")
    
    # Create controller
    mpc = CartPoleMPC(horizon=15, dt=0.05)
    
    # Initial state: cart at 0.5m, pole at 15 degrees
    initial_state = np.array([0.5, 0.0, np.deg2rad(15), 0.0])
    target_state = np.array([0.0, 0.0, 0.0, 0.0])
    
    # Run simulation using the controller
    states, actions = mpc.controller.simulate_trajectory(
        initial_state, target_state, steps=150
    )
    
    # Create animation
    dt = 0.05
    cart_width = 0.3
    cart_height = 0.2
    pole_length = 1.0
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left: Animation
    max_x = max(abs(states[:, 0]).max() + 1, 2)
    ax1.set_xlim(-max_x, max_x)
    ax1.set_ylim(-0.5, pole_length + 0.5)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('Cart-Pole Animation')
    ax1.axhline(y=0, color='k', linewidth=2)
    
    # Cart and pole
    from matplotlib.patches import Rectangle
    cart_patch = Rectangle((0, 0), cart_width, cart_height, fc='blue', ec='black')
    ax1.add_patch(cart_patch)
    pole_line, = ax1.plot([], [], 'o-', lw=3, color='red', markersize=10)
    
    # Target indicator
    ax1.axvline(x=0, color='g', linestyle='--', alpha=0.5, linewidth=2, label='Target Position')
    ax1.plot([0, 0], [cart_height, cart_height + pole_length], 'g--', alpha=0.5, linewidth=2)
    ax1.legend(loc='upper right')
    
    time_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, fontsize=12)
    state_text = ax1.text(0.02, 0.88, '', transform=ax1.transAxes, fontsize=9)
    
    # Right: Real-time plots
    ax2_pos = ax2
    ax2_angle = ax2.twinx()
    
    pos_line, = ax2_pos.plot([], [], 'b-', linewidth=2, label='Cart Position (m)')
    angle_line, = ax2_angle.plot([], [], 'r-', linewidth=2, label='Pole Angle (deg)')
    
    ax2_pos.set_xlabel('Time (s)')
    ax2_pos.set_ylabel('Position (m)', color='b')
    ax2_angle.set_ylabel('Angle (degrees)', color='r')
    ax2_pos.tick_params(axis='y', labelcolor='b')
    ax2_angle.tick_params(axis='y', labelcolor='r')
    ax2_pos.grid(True, alpha=0.3)
    ax2_pos.set_title('State Evolution')
    
    ax2_pos.legend(loc='upper left')
    ax2_angle.legend(loc='upper right')
    
    time_data, pos_data, angle_data = [], [], []
    
    def init():
        pole_line.set_data([], [])
        pos_line.set_data([], [])
        angle_line.set_data([], [])
        time_text.set_text('')
        state_text.set_text('')
        return pole_line, pos_line, angle_line, time_text, state_text
    
    def animate(i):
        x_cart = states[i, 0]
        theta = states[i, 2]
        
        # Update cart position
        cart_patch.set_x(x_cart - cart_width/2)
        cart_patch.set_y(0)
        
        # Update pole
        pole_x = [x_cart, x_cart + pole_length * np.sin(theta)]
        pole_y = [cart_height, cart_height + pole_length * np.cos(theta)]
        pole_line.set_data(pole_x, pole_y)
        
        # Update texts
        time_text.set_text(f'Time: {i * dt:.2f}s')
        state_text.set_text(f'Cart: {x_cart:.2f}m | Pole: {np.rad2deg(theta):.1f}°')
        
        # Update plots
        time_data.append(i * dt)
        pos_data.append(x_cart)
        angle_data.append(np.rad2deg(theta))
        
        pos_line.set_data(time_data, pos_data)
        angle_line.set_data(time_data, angle_data)
        
        # Adjust limits
        ax2_pos.set_xlim(0, max(time_data) + 0.5)
        ax2_pos.set_ylim(min(pos_data) - 0.2, max(pos_data) + 0.2)
        ax2_angle.set_ylim(min(angle_data) - 2, max(angle_data) + 2)
        
        return pole_line, pos_line, angle_line, cart_patch, time_text, state_text
    
    print("Creating animation... (this may take a moment)")
    anim = FuncAnimation(fig, animate, init_func=init,
                        frames=len(states), interval=dt * 1000,
                        blit=False, repeat=True)
    
    plt.tight_layout()
    print("✓ Animation ready! Close the window to continue.")
    plt.show()


def animate_path_following_demo():
    """Animate the path following example."""
    print("\n" + "="*60)
    print("ANIMATING PATH FOLLOWING")
    print("="*60)
    print("Watch the robot track a circular path...")
    
    # Create controller
    mpc = PathFollowingMPC(horizon=10, dt=0.1)
    
    # Generate circular path
    path = mpc.generate_circular_path(radius=3.0, n_points=80)
    
    # Initial state: at origin
    initial_state = np.array([0.0, 0.0, 0.0])
    
    # Run simulation using follow_path method
    states, actions = mpc.follow_path(path, initial_state)
    
    # Calculate errors for visualization
    errors = np.array([np.linalg.norm(states[i, :2] - path[i, :2]) 
                      for i in range(len(states))])
    
    # Create animation
    dt = 0.1
    robot_size = 0.3
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left: Animation
    ax1.set_xlim(-4, 4)
    ax1.set_ylim(-4, 4)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('Robot Path Following Animation')
    
    # Plot desired path
    ax1.plot(path[:, 0], path[:, 1], 'g--', linewidth=2, alpha=0.5, label='Desired Path')
    
    # Robot elements
    robot_body = plt.Circle((0, 0), robot_size, fc='blue', ec='black', alpha=0.8)
    ax1.add_patch(robot_body)
    robot_direction, = ax1.plot([], [], 'r-', linewidth=3)
    robot_trail, = ax1.plot([], [], 'b-', linewidth=1, alpha=0.5, label='Actual Path')
    
    # Current target point
    target_point, = ax1.plot([], [], 'ro', markersize=10, label='Current Target')
    
    ax1.legend(loc='upper right')
    
    time_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, fontsize=12)
    error_text = ax1.text(0.02, 0.88, '', transform=ax1.transAxes, fontsize=10)
    
    # Right: Error plot
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Position Error (m)')
    ax2.set_title('Tracking Error')
    ax2.grid(True, alpha=0.3)
    error_line, = ax2.plot([], [], 'r-', linewidth=2)
    
    trail_x, trail_y = [], []
    time_data, error_data = [], []
    
    def init():
        robot_direction.set_data([], [])
        robot_trail.set_data([], [])
        target_point.set_data([], [])
        error_line.set_data([], [])
        time_text.set_text('')
        error_text.set_text('')
        return robot_direction, robot_trail, target_point, error_line, time_text, error_text
    
    def animate(i):
        x, y, theta = states[i, 0], states[i, 1], states[i, 2]
        
        # Update robot position
        robot_body.center = (x, y)
        
        # Update direction indicator
        dir_length = robot_size * 1.5
        dir_x = [x, x + dir_length * np.cos(theta)]
        dir_y = [y, y + dir_length * np.sin(theta)]
        robot_direction.set_data(dir_x, dir_y)
        
        # Update trail
        trail_x.append(x)
        trail_y.append(y)
        robot_trail.set_data(trail_x, trail_y)
        
        # Update target point
        target_point.set_data([path[i, 0]], [path[i, 1]])
        
        # Update texts
        time_text.set_text(f'Time: {i * dt:.2f}s')
        error_text.set_text(f'Error: {errors[i]:.2f}m')
        
        # Update error plot
        time_data.append(i * dt)
        error_data.append(errors[i])
        error_line.set_data(time_data, error_data)
        
        ax2.set_xlim(0, max(time_data) + 0.5)
        ax2.set_ylim(0, max(error_data) + 0.5)
        
        return robot_direction, robot_trail, target_point, error_line, robot_body, time_text, error_text
    
    print("Creating animation... (this may take a moment)")
    anim = FuncAnimation(fig, animate, init_func=init,
                        frames=len(states), interval=dt * 1000,
                        blit=False, repeat=True)
    
    plt.tight_layout()
    print("✓ Animation ready! Close the window to continue.")
    plt.show()


def main():
    """Run all animated demonstrations."""
    print("\n" + "🎬 " * 20)
    print("MODEL PREDICTIVE CONTROL - ANIMATED DEMOS")
    print("🎬 " * 20)
    
    if len(sys.argv) > 1:
        demo = sys.argv[1]
        if demo == "pendulum" or demo == "1":
            animate_pendulum_demo()
        elif demo == "cart-pole" or demo == "2":
            animate_cart_pole_demo()
        elif demo == "path" or demo == "3":
            animate_path_following_demo()
        else:
            print(f"Unknown demo: {demo}")
            print("Usage: python animate_demo.py [pendulum|cart-pole|path]")
            print("   or: python animate_demo.py [1|2|3]")
            sys.exit(1)
    else:
        # Run all demos
        animate_pendulum_demo()
        animate_cart_pole_demo()
        animate_path_following_demo()
    
    print("\n" + "🎉 " * 20)
    print("ALL ANIMATIONS COMPLETED!")
    print("🎉 " * 20)
    print("\nTip: Run individual animations with:")
    print("  python animate_demo.py pendulum")
    print("  python animate_demo.py cart-pole")
    print("  python animate_demo.py path")


if __name__ == "__main__":
    main()
