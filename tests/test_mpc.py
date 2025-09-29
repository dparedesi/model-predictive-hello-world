"""Tests for MPC components."""

import numpy as np
import pytest
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mpc import MPCController, LinearWorldModel
from src.mpc.world_model import NonlinearWorldModel


class TestWorldModel:
    """Test world model implementations."""
    
    def test_linear_world_model(self):
        """Test linear world model prediction."""
        # Simple 2D system
        A = np.array([[1, 0.1], [0, 1]])
        B = np.array([[0], [0.1]])
        
        model = LinearWorldModel(A, B)
        
        state = np.array([1.0, 0.0])
        action = np.array([1.0])
        
        next_state = model.predict(state, action)
        expected = A @ state + B @ action
        
        np.testing.assert_array_almost_equal(next_state, expected)
    
    def test_linearization(self):
        """Test linearization of nonlinear model."""
        
        class SimpleNonlinear(NonlinearWorldModel):
            def dynamics(self, state, action):
                # x_dot = x^2 + u
                return np.array([state[0]**2 + action[0]])
        
        model = SimpleNonlinear(state_dim=1, action_dim=1, dt=0.01)
        
        # Linearize around x=2, u=0
        state = np.array([2.0])
        A, B = model.get_dynamics_matrices(state)
        
        # At x=2, df/dx = 2x = 4 (approximately with discretization)
        # df/du = 1
        assert abs(A[0, 0] - 1.04) < 0.01  # 1 + dt * 4
        assert abs(B[0, 0] - 0.01) < 0.001  # dt * 1


class TestMPCController:
    """Test MPC controller."""
    
    def test_mpc_planning(self):
        """Test basic MPC planning."""
        # Simple linear system
        A = np.array([[1, 0.1], [0, 1]])
        B = np.array([[0], [0.1]])
        
        model = LinearWorldModel(A, B)
        controller = MPCController(model, horizon=5)
        
        current_state = np.array([1.0, 0.0])
        target_state = np.array([0.0, 0.0])
        
        action = controller.plan(current_state, target_state)
        
        # Action should be negative to reduce position
        assert action[0] < 0
    
    def test_constraints(self):
        """Test that constraints are respected."""
        A = np.eye(2)
        B = np.array([[1, 0], [0, 1]])
        
        model = LinearWorldModel(A, B)
        
        # Set action constraints
        action_constraints = (np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
        
        controller = MPCController(
            model, 
            horizon=5,
            action_constraints=action_constraints
        )
        
        current_state = np.array([5.0, 5.0])
        target_state = np.array([0.0, 0.0])
        
        action = controller.plan(current_state, target_state)
        
        # Check constraints are satisfied
        assert np.all(action >= -1.0)
        assert np.all(action <= 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])