"""Model Predictive Controller implementation."""

import numpy as np
import cvxpy as cp
from typing import Optional, Callable, Tuple
from .world_model import WorldModel


class MPCController:
    """Basic Model Predictive Controller."""
    
    def __init__(
        self,
        world_model: WorldModel,
        horizon: int = 10,
        Q: Optional[np.ndarray] = None,
        R: Optional[np.ndarray] = None,
        state_constraints: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        action_constraints: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ):
        """
        Initialize MPC controller.
        
        Args:
            world_model: Model of the system dynamics
            horizon: Prediction horizon
            Q: State cost matrix (default: identity)
            R: Action cost matrix (default: 0.1 * identity)
            state_constraints: (lower_bounds, upper_bounds) for states
            action_constraints: (lower_bounds, upper_bounds) for actions
        """
        self.model = world_model
        self.horizon = horizon
        
        # Default cost matrices
        self.Q = Q if Q is not None else np.eye(world_model.state_dim)
        self.R = R if R is not None else 0.1 * np.eye(world_model.action_dim)
        
        # Constraints
        self.state_constraints = state_constraints
        self.action_constraints = action_constraints
        
        # Pre-allocate optimization variables
        self._setup_optimization_problem()
    
    def _setup_optimization_problem(self):
        """Set up the optimization problem structure."""
        n = self.model.state_dim
        m = self.model.action_dim
        H = self.horizon
        
        # Decision variables
        self.x = cp.Variable((n, H + 1))  # States
        self.u = cp.Variable((m, H))      # Actions
        
        # Parameters (will be updated each time)
        self.x0 = cp.Parameter(n)         # Initial state
        self.x_ref = cp.Parameter(n)      # Reference state
    
    def plan(
        self,
        current_state: np.ndarray,
        target_state: np.ndarray,
        warm_start: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Plan optimal action sequence using MPC.
        
        Args:
            current_state: Current state of the system
            target_state: Desired target state
            warm_start: Initial guess for actions (optional)
        
        Returns:
            First action of the optimal sequence
        """
        # Update parameters
        self.x0.value = current_state
        self.x_ref.value = target_state
        
        # Build constraints list
        constraints = [self.x[:, 0] == self.x0]
        
        # Dynamics constraints
        for t in range(self.horizon):
            # Linearize around current trajectory (for nonlinear models)
            if hasattr(self.model, 'get_dynamics_matrices'):
                A, B = self.model.get_dynamics_matrices(current_state)
                constraints.append(
                    self.x[:, t + 1] == A @ self.x[:, t] + B @ self.u[:, t]
                )
        
        # State and action constraints
        if self.state_constraints is not None:
            x_min, x_max = self.state_constraints
            for t in range(self.horizon + 1):
                constraints.append(self.x[:, t] >= x_min)
                constraints.append(self.x[:, t] <= x_max)
        
        if self.action_constraints is not None:
            u_min, u_max = self.action_constraints
            for t in range(self.horizon):
                constraints.append(self.u[:, t] >= u_min)
                constraints.append(self.u[:, t] <= u_max)
        
        # Cost function
        cost = 0
        for t in range(self.horizon):
            state_error = self.x[:, t] - self.x_ref
            cost += cp.quad_form(state_error, self.Q)
            cost += cp.quad_form(self.u[:, t], self.R)
        
        # Terminal cost
        terminal_error = self.x[:, self.horizon] - self.x_ref
        cost += cp.quad_form(terminal_error, 10 * self.Q)
        
        # Solve optimization problem
        problem = cp.Problem(cp.Minimize(cost), constraints)
        problem.solve(solver=cp.OSQP, warm_start=True)
        
        if problem.status not in ["optimal", "optimal_inaccurate"]:
            print(f"Warning: MPC optimization failed with status {problem.status}")
            return np.zeros(self.model.action_dim)
        
        # Return first action (receding horizon principle)
        return self.u.value[:, 0]
    
    def simulate_trajectory(
        self,
        initial_state: np.ndarray,
        target_state: np.ndarray,
        steps: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate full trajectory using MPC.
        
        Returns:
            states: Array of states over time
            actions: Array of actions taken
        """
        states = np.zeros((steps + 1, self.model.state_dim))
        actions = np.zeros((steps, self.model.action_dim))
        
        states[0] = initial_state
        current_state = initial_state
        
        for t in range(steps):
            # Get MPC action
            action = self.plan(current_state, target_state)
            actions[t] = action
            
            # Apply action and get next state
            next_state = self.model.predict(current_state, action)
            states[t + 1] = next_state
            current_state = next_state
            
            # Check if we've reached the target
            if np.linalg.norm(current_state - target_state) < 0.01:
                print(f"Target reached at step {t}")
                return states[:t+2], actions[:t+1]
        
        return states, actions