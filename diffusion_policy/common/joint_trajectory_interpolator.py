import numpy as np
import scipy.interpolate as si
from typing import List

class JointTrajectoryInterpolator:
    """
    Joint space trajectory interpolator with velocity limits.
    Similar to PoseTrajectoryInterpolator but for joint angles.
    """
    
    def __init__(self, times: List[float], joint_positions: List[np.ndarray]):
        """
        times: list of timestamps
        joint_positions: list of 6D joint angle arrays (in radians)
        """
        assert len(times) == len(joint_positions)
        assert len(times) >= 1
        
        self.times = np.array(times)
        self.joint_positions = np.array(joint_positions)
        
        # Build interpolator
        if len(times) == 1:
            # Constant
            self.interp = lambda t: joint_positions[0]
        else:
            # Linear interpolation for each joint
            self.interp = si.interp1d(
                self.times, 
                self.joint_positions, 
                axis=0,
                kind='linear',
                fill_value='extrapolate',
                bounds_error=False
            )
    
    def __call__(self, t: float) -> np.ndarray:
        """Get interpolated joint angles at time t"""
        result = self.interp(t)
        if isinstance(result, np.ndarray):
            return result
        return np.array(result)
    
    def schedule_waypoint(
        self, 
        joints: np.ndarray,
        time: float,
        max_joint_speed: float,
        curr_time: float,
        last_waypoint_time: float
    ):
        """
        Schedule a waypoint at target time with velocity constraint.
        
        joints: target joint angles (6D)
        time: target time to reach joints
        max_joint_speed: maximum joint velocity (rad/s)
        curr_time: current time
        last_waypoint_time: time of last scheduled waypoint
        """
        assert time > curr_time
        joints = np.array(joints)
        assert joints.shape == (6,)
        
        # Get current interpolated position
        curr_joints = self(curr_time)
        
        # Calculate required velocity
        duration = time - curr_time
        joint_diff = joints - curr_joints
        required_speed = np.max(np.abs(joint_diff)) / duration
        
        # Check velocity constraint
        if required_speed > max_joint_speed:
            # Need to insert intermediate waypoint
            # Calculate time needed to reach target
            min_duration = np.max(np.abs(joint_diff)) / max_joint_speed
            time = curr_time + min_duration
        
        # Append waypoint
        new_times = np.append(self.times, time)
        new_positions = np.vstack([self.joint_positions, joints])
        
        return JointTrajectoryInterpolator(
            times=new_times.tolist(),
            joint_positions=new_positions.tolist()
        )
    
    def drive_to_waypoint(
        self,
        joints: np.ndarray,
        time: float,
        curr_time: float,
        max_joint_speed: float
    ):
        """
        Drive to waypoint, replacing all future waypoints.
        
        joints: target joint angles (6D)
        time: target time to reach joints
        curr_time: current time
        max_joint_speed: maximum joint velocity (rad/s)
        """
        joints = np.array(joints)
        assert joints.shape == (6,)
        assert time > curr_time
        
        # Get current interpolated position
        curr_joints = self(curr_time)
        
        # Calculate required velocity
        duration = time - curr_time
        joint_diff = joints - curr_joints
        required_speed = np.max(np.abs(joint_diff)) / duration
        
        # Check velocity constraint
        if required_speed > max_joint_speed:
            # Adjust time to meet velocity constraint
            min_duration = np.max(np.abs(joint_diff)) / max_joint_speed
            time = curr_time + min_duration
        
        # Create new interpolator with only current and target
        return JointTrajectoryInterpolator(
            times=[curr_time, time],
            joint_positions=[curr_joints, joints]
        )
