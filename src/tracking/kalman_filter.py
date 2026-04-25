"""
Kalman Filter
==============
State estimation for target tracking using Kalman filtering.
Handles motion prediction and measurement update.
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class KalmanState:
    """Kalman filter state representation."""
    x: float  # Center x
    y: float  # Center y
    w: float  # Width
    h: float  # Height
    vx: float  # Velocity x
    vy: float  # Velocity y
    
    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.w, self.h, self.vx, self.vy])
    
    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'KalmanState':
        return cls(
            x=float(arr[0]),
            y=float(arr[1]),
            w=float(arr[2]),
            h=float(arr[3]),
            vx=float(arr[4]) if len(arr) > 4 else 0.0,
            vy=float(arr[5]) if len(arr) > 5 else 0.0,
        )
    
    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Get bounding box as (x, y, w, h)."""
        return (
            int(self.x - self.w / 2),
            int(self.y - self.h / 2),
            int(self.w),
            int(self.h)
        )
    
    @property
    def center(self) -> Tuple[int, int]:
        return (int(self.x), int(self.y))
    
    @property
    def speed(self) -> float:
        return np.sqrt(self.vx**2 + self.vy**2)


class KalmanFilter:
    """
    Kalman Filter for bounding box tracking.
    
    State vector: [x, y, w, h, vx, vy]
        - (x, y): Center position
        - (w, h): Width and height
        - (vx, vy): Velocity
    
    Measurement vector: [x, y, w, h]
    
    Optimized for:
        - High-speed targets (up to 100 pixels/frame)
        - Smooth motion prediction
        - Occlusion handling
    
    Example:
        >>> kf = KalmanFilter()
        >>> kf.init(x=100, y=200, w=50, h=50)
        >>> predicted = kf.predict()
        >>> updated = kf.update(x=105, y=210, w=52, h=48)
    """
    
    def __init__(
        self,
        process_noise: float = 0.01,
        measurement_noise: float = 0.1,
        dt: float = 1.0,
    ):
        """
        Initialize Kalman filter.
        
        Args:
            process_noise: Process noise covariance (smaller = smoother)
            measurement_noise: Measurement noise (smaller = trust measurements more)
            dt: Time step between measurements
        """
        self.dt = dt
        
        # State dimension
        self.state_dim = 6  # [x, y, w, h, vx, vy]
        self.meas_dim = 4   # [x, y, w, h]
        
        # State transition matrix (constant velocity model)
        self.F = np.array([
            [1, 0, 0, 0, dt, 0],   # x = x + vx*dt
            [0, 1, 0, 0, 0, dt],   # y = y + vy*dt
            [0, 0, 1, 0, 0, 0],    # w (constant)
            [0, 0, 0, 1, 0, 0],    # h (constant)
            [0, 0, 0, 0, 1, 0],    # vx (constant velocity)
            [0, 0, 0, 0, 0, 1],    # vy (constant velocity)
        ], dtype=np.float64)
        
        # Measurement matrix
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
        ], dtype=np.float64)
        
        # Process noise covariance
        self.Q = np.eye(self.state_dim) * process_noise
        # More noise for velocity (they're estimated)
        self.Q[4, 4] = process_noise * 10
        self.Q[5, 5] = process_noise * 10
        
        # Measurement noise covariance
        self.R = np.eye(self.meas_dim) * measurement_noise
        
        # State estimate
        self.x = np.zeros(self.state_dim)
        
        # Error covariance
        self.P = np.eye(self.state_dim) * 1.0
        
        # Identity matrix
        self.I = np.eye(self.state_dim)
        
        self._initialized = False
        self._age = 0
    
    def init(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        vx: float = 0.0,
        vy: float = 0.0,
    ) -> KalmanState:
        """
        Initialize filter with first measurement.
        
        Args:
            x, y: Center position
            w, h: Width and height
            vx, vy: Initial velocity (0 if unknown)
            
        Returns:
            Initial state
        """
        self.x = np.array([x, y, w, h, vx, vy], dtype=np.float64)
        
        # Initialize covariance
        self.P = np.eye(self.state_dim)
        # Higher uncertainty for velocity since we don't know it
        self.P[4, 4] = 100.0
        self.P[5, 5] = 100.0
        
        self._initialized = True
        self._age = 0
        
        return KalmanState.from_array(self.x)
    
    def init_from_bbox(self, bbox: Tuple[int, int, int, int]) -> KalmanState:
        """
        Initialize from bounding box (x, y, w, h).
        
        Args:
            bbox: Bounding box as (x, y, width, height)
            
        Returns:
            Initial state
        """
        x, y, w, h = bbox
        center_x = x + w / 2
        center_y = y + h / 2
        return self.init(center_x, center_y, w, h)
    
    def predict(self) -> KalmanState:
        """
        Predict next state without measurement.
        
        Returns:
            Predicted state
        """
        if not self._initialized:
            raise RuntimeError("Filter not initialized. Call init() first.")
        
        # State prediction: x = F * x
        self.x = self.F @ self.x
        
        # Covariance prediction: P = F * P * F' + Q
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        self._age += 1
        
        return KalmanState.from_array(self.x)
    
    def update(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
    ) -> KalmanState:
        """
        Update state with measurement.
        
        Args:
            x, y: Measured center position
            w, h: Measured width and height
            
        Returns:
            Updated state
        """
        if not self._initialized:
            return self.init(x, y, w, h)
        
        # Measurement
        z = np.array([x, y, w, h])
        
        # Innovation (measurement residual)
        y_residual = z - self.H @ self.x
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # State update
        self.x = self.x + K @ y_residual
        
        # Covariance update
        self.P = (self.I - K @ self.H) @ self.P
        
        self._age = 0
        
        return KalmanState.from_array(self.x)
    
    def update_from_bbox(self, bbox: Tuple[int, int, int, int]) -> KalmanState:
        """
        Update from bounding box (x, y, w, h).
        
        Args:
            bbox: Bounding box as (x, y, width, height)
            
        Returns:
            Updated state
        """
        x, y, w, h = bbox
        center_x = x + w / 2
        center_y = y + h / 2
        return self.update(center_x, center_y, w, h)
    
    def get_state(self) -> KalmanState:
        """Get current state."""
        return KalmanState.from_array(self.x)
    
    def get_predicted_position(self, steps: int = 1) -> Tuple[float, float]:
        """
        Predict position N steps ahead without updating state.
        
        Args:
            steps: Number of time steps to predict
            
        Returns:
            Predicted (x, y) center position
        """
        state = self.x.copy()
        for _ in range(steps):
            state = self.F @ state
        return (state[0], state[1])
    
    def get_velocity(self) -> Tuple[float, float]:
        """Get current velocity estimate."""
        return (self.x[4], self.x[5])
    
    @property
    def age(self) -> int:
        """Get number of frames since last update."""
        return self._age
    
    @property
    def is_initialized(self) -> bool:
        return self._initialized


class KalmanTracker:
    """
    Wrapper class that manages a Kalman filter for single object tracking.
    Includes track state management (tentative, confirmed, lost).
    """
    
    def __init__(
        self,
        track_id: int,
        bbox: Tuple[int, int, int, int],
        confidence: float = 1.0,
        process_noise: float = 0.01,
        measurement_noise: float = 0.1,
    ):
        """
        Initialize tracker.
        
        Args:
            track_id: Unique track identifier
            bbox: Initial bounding box (x, y, w, h)
            confidence: Initial detection confidence
            process_noise: Kalman filter process noise
            measurement_noise: Kalman filter measurement noise
        """
        self.track_id = track_id
        self.confidence = confidence
        
        # Initialize Kalman filter
        self.kf = KalmanFilter(
            process_noise=process_noise,
            measurement_noise=measurement_noise
        )
        self.kf.init_from_bbox(bbox)
        
        # Track state
        self.hits = 1
        self.misses = 0
        self.age = 0
        self.time_since_update = 0
        
        # History
        self.trajectory = [self.kf.get_state().center]
        self.max_trajectory_length = 100
    
    def predict(self) -> KalmanState:
        """Predict next state."""
        self.age += 1
        self.time_since_update += 1
        state = self.kf.predict()
        return state
    
    def update(self, bbox: Tuple[int, int, int, int], confidence: float = 1.0) -> KalmanState:
        """Update with measurement."""
        self.hits += 1
        self.misses = 0
        self.time_since_update = 0
        self.confidence = confidence
        
        state = self.kf.update_from_bbox(bbox)
        
        # Update trajectory
        self.trajectory.append(state.center)
        if len(self.trajectory) > self.max_trajectory_length:
            self.trajectory.pop(0)
        
        return state
    
    def mark_missed(self) -> None:
        """Mark as missed (no matching detection)."""
        self.misses += 1
    
    def get_bbox(self) -> Tuple[int, int, int, int]:
        """Get current bounding box."""
        return self.kf.get_state().bbox
    
    def get_state(self) -> KalmanState:
        """Get current state."""
        return self.kf.get_state()
    
    def get_trajectory(self, length: int = 30) -> list:
        """Get recent trajectory points."""
        return self.trajectory[-length:]
