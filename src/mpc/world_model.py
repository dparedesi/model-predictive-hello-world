# World model for MPC"""World model abstractions for MPC."""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Optional


class WorldModel(ABC):
    """Abstract base class for world models used in MPC."""
    
    def __init__(self, state_dim: int, action_dim: int):
        self.state_dim = state_dim
        self.action_dim = action_dim
    
    @abstractmethod
    def predict(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Predict next state given current state and action."""
        pass
    
    @abstractmethod
    def get_dynamics_matrices(self, state: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Get linearized dynamics matrices A, B at given state."""
        pass


class LinearWorldModel(WorldModel):
    """Linear world model: x_{t+1} = A*x_t + B*u_t"""
    
    def __init__(self, A: np.ndarray, B: np.ndarray):
        state_dim = A.shape[0]
        action_dim = B.shape[1]
        super().__init__(state_dim, action_dim)
        self.A = A
        self.B = B
    
    def predict(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Linear prediction."""
        return self.A @ state + self.B @ action
    
    def get_dynamics_matrices(self, state: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return constant dynamics matrices."""
        return self.A, self.B


class NonlinearWorldModel(WorldModel):
    """Base class for nonlinear world models."""
    
    def __init__(self, state_dim: int, action_dim: int, dt: float = 0.01):
        super().__init__(state_dim, action_dim)
        self.dt = dt
    
    @abstractmethod
    def dynamics(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Define the continuous-time dynamics dx/dt = f(x, u)."""
        pass
    
    def predict(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Integrate dynamics using Euler method."""
        state_dot = self.dynamics(state, action)
        return state + self.dt * state_dot
    
    def get_dynamics_matrices(self, state: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Linearize dynamics around given state (numerical differentiation)."""
        if state is None:
            state = np.zeros(self.state_dim)
        
        eps = 1e-6
        A = np.zeros((self.state_dim, self.state_dim))
        B = np.zeros((self.state_dim, self.action_dim))
        
        # Numerical linearization
        zero_action = np.zeros(self.action_dim)
        f0 = self.predict(state, zero_action)
        
        # Compute A matrix (df/dx)
        for i in range(self.state_dim):
            state_perturbed = state.copy()
            state_perturbed[i] += eps
            fi = self.predict(state_perturbed, zero_action)
            A[:, i] = (fi - f0) / eps
        
        # Compute B matrix (df/du)
        for j in range(self.action_dim):
            action_perturbed = zero_action.copy()
            action_perturbed[j] += eps
            fj = self.predict(state, action_perturbed)
            B[:, j] = (fj - f0) / eps
        
        return A, B