"""Visualization utilities for MPC examples."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import Optional, Tuple


def plot_trajectory(
    states: np.ndarray,
    actions: Optional[np.ndarray] = None,
    target_state: Optional[np.ndarray] = None,
    state_labels: Optional[list] = None,
    action_labels: Optional[list] = None
):
    """Plot state and action trajectories over time."""
    time_steps = len(states)
    time = np.arange(time_steps)
    
    n_states = states.shape[1]
    n_plots = n_states + (len(actions[0]) if actions is not None else 0)
    
    fig, axes = plt.subplots(n_plots, 1, figsize=(10, 3 * n_plots))
    if n_plots == 1:
        axes = [axes]
    
    # Plot states
    for i in range(n_states):
        axes[i].plot(time, states[:, i], 'b-', linewidth=2)
        if target_state is not None:
            axes[i].axhline(y=target_state[i], color='r', linestyle='--', label='Target')
        
        label = state_labels[i] if state_labels else f'State {i}'
        axes[i].set_ylabel(label)
        axes[i].grid(True)
        axes[i].legend()
    
    # Plot actions
    if actions is not None:
        action_time = np.arange(len(actions))
        for j, ax in enumerate(axes[n_states:]):
            ax.plot(action_time, actions[:, j], 'g-', linewidth=2)
            label = action_labels[j] if action_labels else f'Action {j}'
            ax.set_ylabel(label)
            ax.grid(True)
    
    axes[-1].set_xlabel('Time Step')
    plt.tight_layout()
    return fig


def plot_phase_portrait(
    states: np.ndarray,
    x_idx: int = 0,
    y_idx: int = 1,
    x_label: str = 'State 0',
    y_label: str = 'State 1'
):
    """Plot phase portrait of the system."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot trajectory
    ax.plot(states[:, x_idx], states[:, y_idx], 'b-', linewidth=2, alpha=0.7)
    
    # Mark start and end
    ax.plot(states[0, x_idx], states[0, y_idx], 'go', markersize=10, label='Start')
    ax.plot(states[-1, x_idx], states[-1, y_idx], 'ro', markersize=10, label='End')
    
    # Add arrows to show direction
    n_arrows = min(20, len(states) // 10)
    arrow_indices = np.linspace(0, len(states) - 2, n_arrows, dtype=int)
    
    for idx in arrow_indices:
        dx = states[idx + 1, x_idx] - states[idx, x_idx]
        dy = states[idx + 1, y_idx] - states[idx, y_idx]
        ax.arrow(states[idx, x_idx], states[idx, y_idx], dx, dy,
                head_width=0.05, head_length=0.05, fc='blue', ec='blue', alpha=0.5)
    
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title('Phase Portrait')
    ax.grid(True)
    ax.legend()
    
    return fig


def animate_pendulum(states: np.ndarray, L: float = 1.0, dt: float = 0.05):
    """Animate pendulum motion."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-1.5 * L, 1.5 * L)
    ax.set_ylim(-1.5 * L, 1.5 * L)
    ax.set_aspect('equal')
    ax.grid(True)
    
    line, = ax.plot([], [], 'o-', lw=2, color='blue')
    trace, = ax.plot([], [], '-', lw=1, alpha=0.3, color='red')
    
    trace_x, trace_y = [], []
    
    def init():
        line.set_data([], [])
        trace.set_data([], [])
        return line, trace
    
    def animate(i):
        theta = states[i, 0]  # Assuming first state is angle
        x = [0, L * np.sin(theta)]
        y = [0, -L * np.cos(theta)]
        
        line.set_data(x, y)
        
        # Add to trace
        trace_x.append(x[1])
        trace_y.append(y[1])
        trace.set_data(trace_x, trace_y)
        
        ax.set_title(f'Time: {i * dt:.2f}s')
        return line, trace
    
    anim = FuncAnimation(fig, animate, init_func=init,
                        frames=len(states), interval=dt * 1000,
                        blit=True, repeat=True)
    
    return anim