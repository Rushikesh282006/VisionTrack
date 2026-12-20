"""
VisionTrack - 8-State Bounding-Box Kalman Filter (Phase 2)
==========================================================
State vector x (8D):
    [cx, cy, a, h, vx, vy, va, vh]^T
    - cx, cy: bounding box center coordinates (pixels)
    - a:      aspect ratio (width / height)
    - h:      height (pixels)
    - vx..vh: first-order constant velocities per frame (dt = 1)

Measurement vector z (4D):
    [cx, cy, a, h]^T from YOLO detections.
"""

import numpy as np


def bbox_to_z(bbox: tuple[float, float, float, float]) -> np.ndarray:
    """
    Converts (xmin, ymin, xmax, ymax) pixel box into 4D measurement [cx, cy, a, h].
    """
    # TODO (Task 1A): Extract xmin, ymin, xmax, ymax from bbox.
    # Compute width w = max(1e-6, xmax - xmin) and height h = max(1e-6, ymax - ymin).
    # Compute cx, cy, and aspect ratio a = w / h.
    # Return np.array([cx, cy, a, h], dtype=np.float64).
    xmin,ymin,xmax,ymax = bbox
    width = max(1e-6,xmax-xmin)
    height = max(1e-6,ymax-ymin)
    cx =(xmax+xmin) / 2.0
    cy = (ymax+ymin) / 2.0

    a = width / height

    return np.array([cx,cy,a,height],dtype=np.float64)


def z_to_bbox(z: np.ndarray) -> tuple[float, float, float, float]:
    """
    Converts 4D measurement or first 4 elements of 8D state [cx, cy, a, h, ...]
    back into (xmin, ymin, xmax, ymax) pixel coordinates.
    """
    # TODO (Task 1B): Extract cx, cy, a, h = z[0], z[1], z[2], z[3].
    # Recover w = a * h, then compute xmin, ymin, xmax, ymax.
    # Return (float(xmin), float(ymin), float(xmax), float(ymax)).
    cx,cy,a,h = z[:4]
    w = a * h
    xmax = cx + (w/2.0)
    xmin = cx - (w/2.0)
    ymin = cy - (h/2.0)
    ymax = cy + (h/2.0)

    return (xmin,ymin,xmax,ymax)


class KalmanFilter:
    """
    Linear constant-velocity Kalman Filter for 2D bounding-box tracking (ByteTrack style).
    """

    def __init__(self, dt: float = 1.0) -> None:
        self.dt = dt
        self.ndim = 4

        # Noise scale weights relative to bounding box height `h`
        # (larger/closer boxes tolerate larger pixel variance than distant tiny boxes)
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

        # TODO (Task 1C): Build the (8, 8) state transition matrix self._motion_mat (F).
        # Start with np.eye(8, dtype=np.float64), then set F[i, i + 4] = dt for i in 0..3.
        
        F = np.eye(8, dtype = np.float64)
        for i in range(4):
            F[i,i+4] = dt

        self._motion_mat = F
        

        # TODO (Task 1D): Build the (4, 8) measurement matrix self._update_mat (H).
        # H maps the 8D state [cx, cy, a, h, vx, vy, va, vh] -> 4D measurement [cx, cy, a, h].
        # Hint: np.eye(4, 8, dtype=np.float64).
        H = np.eye(4, 8, dtype = np.float64)

        self._update_mat = H


    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Creates initial 8D state mean and (8, 8) covariance matrix from first detection z.
        """
        # TODO (Task 2A):
        # 1. mean_pos = measurement (shape (4,)), mean_vel = np.zeros(4)
        #    mean = np.r_[mean_pos, mean_vel]
        # 2. Build std vector (8 elements) scaled by h = max(measurement[3], 1.0):
        #    pos_std = [2*w_p*h, 2*w_p*h, 1e-2, 2*w_p*h]
        #    vel_std = [10*w_v*h, 10*w_v*h, 1e-5, 10*w_v*h]
        #    covariance = np.diag(np.square(std))
        mean_pos = measurement
        mean_vel = np.zeros(4)
        mean = np.r_[mean_pos, mean_vel]

        w_p = self._std_weight_position
        w_v = self._std_weight_velocity
        h = max(measurement[3], 1.0)
    
        pos_std = [2*w_p*h, 2*w_p*h, 1e-2, 2*w_p*h]
        vel_std = [10*w_v*h, 10*w_v*h, 1e-5, 10*w_v*h]
        std = np.r_[pos_std,vel_std]
        covariance = np.diag(np.square(std))

        return (mean, covariance)

    def predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Runs Kalman time-update (prior prediction):
            x_pred = F @ x
            P_pred = F @ P @ F^T + Q
        """
        # TODO (Task 2B):
        # 1. Compute height-scaled process noise std (8 elements) using h = max(mean[3], 1.0):
        #    std_pos = [w_p*h, w_p*h, 1e-2, w_p*h]
        #    std_vel = [w_v*h, w_v*h, 1e-5, w_v*h]
        #    Q = np.diag(np.square(np.r_[std_pos, std_vel]))
        # 2. Compute mean_pred = self._motion_mat @ mean
        # 3. Compute cov_pred = self._motion_mat @ covariance @ self._motion_mat.T + Q
        # 4. Clamp aspect ratio & height > 1e-4 if needed? (keep linear prediction clean; clamp on z_to_bbox if needed)
        # Return (mean_pred, cov_pred)
        h = max(mean[3], 1.0)
        w_p = self._std_weight_position
        w_v = self._std_weight_velocity
        std_pos = [w_p*h, w_p*h, 1e-2, w_p*h]
        std_vel = [w_v*h, w_v*h, 1e-5, w_v*h]
        Q = np.diag(np.square(np.r_[std_pos, std_vel]))

        mean_pred = self._motion_mat @ mean
        cov_pred = self._motion_mat @ covariance @ self._motion_mat.T + Q

        return (mean_pred, cov_pred)

        


    def project(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Projects 8D state distribution into 4D measurement space:
            z_pred = H @ x
            S      = H @ P @ H^T + R
        """
        # TODO (Task 2C):
        # 1. Build measurement noise std (4 elements) using h = max(mean[3], 1.0):
        #    std = [w_p*h, w_p*h, 1e-1, w_p*h]
        #    R = np.diag(np.square(std))
        # 2. z_pred = self._update_mat @ mean
        # 3. S = self._update_mat @ covariance @ self._update_mat.T + R
        # Return (z_pred, S)
        h = max(mean[3],1.0)
        w_p = self._std_weight_position
        std = [w_p*h, w_p*h, 1e-1, w_p*h]
        R = np.diag(np.square(std))
        z_pred = self._update_mat @ mean
        S = self._update_mat @ covariance @ self._update_mat.T + R

        return (z_pred, S)

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Runs Kalman measurement update given matched detection z:
            y = z - z_pred
            K = P @ H^T @ S^{-1}
            x_new = x + K @ y
            P_new = P - K @ H @ P   (or (I - K @ H) @ P)
        """
        # TODO (Task 2D):
        # 1. z_pred, S = self.project(mean, covariance)
        # 2. Compute Kalman gain K:
        #    K = covariance @ self._update_mat.T @ np.linalg.inv(S)
        #    (Bonus: np.linalg.solve(S.T, self._update_mat @ covariance).T is numerically cleaner!)
        # 3. innovation = measurement - z_pred
        # 4. new_mean = mean + K @ innovation
        # 5. I_KH = np.eye(8) - K @ self._update_mat
        #    new_cov = I_KH @ covariance
        # Return (new_mean, new_cov)

        z_pred, S = self.project(mean, covariance)
        K = covariance @ self._update_mat.T @ np.linalg.inv(S)
        innovation = measurement - z_pred
        new_mean = mean + K @ innovation
        I_KH = np.eye(8) - K @ self._update_mat
        new_cov = I_KH @ covariance
        
        return (new_mean, new_cov)