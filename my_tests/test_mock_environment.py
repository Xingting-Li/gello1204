#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mock test script for robot force system - simulates full environment without hardware
"""
import time
import numpy as np
from multiprocessing.managers import SharedMemoryManager
import os

# Disable GUI
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

class MockRealsense:
    """Mock RealSense camera that generates fake images"""
    def __init__(self):
        self.cameras = ['mock_camera_0', 'mock_camera_1']  # Simulate 2 cameras

    def get_vis(self):
        # Generate fake camera data
        h, w = 480, 640
        fake_image = np.random.randint(0, 255, (2, h, w, 3), dtype=np.uint8)  # 2 cameras
        return {'color': fake_image}

    def get(self, k=1, out=None):
        # Generate fake camera data for get_obs
        h, w = 480, 640
        fake_data = {}
        for i in range(len(self.cameras)):
            fake_data[i] = {
                'color': np.random.randint(0, 255, (k, h, w, 3), dtype=np.uint8),
                'timestamp': np.array([time.time()] * k)
            }
        return fake_data

class MockRobot:
    """Mock robot that doesn't connect to real hardware"""
    def __init__(self):
        self.is_ready = True

    def start(self, wait=True):
        print("✓ Mock robot started")

    def stop(self, wait=True):
        print("✓ Mock robot stopped")

    def start_wait(self):
        pass

    def stop_wait(self):
        pass

    def get_all_state(self):
        # Return fake robot state
        return {
            'robot_receive_timestamp': np.array([time.time()]),
            'ActualTCPPose': np.random.rand(6),
            'ActualTCPSpeed': np.random.rand(6),
            'ActualQ': np.random.rand(6),
            'ActualQd': np.random.rand(6),
            'ActualCurrent': np.random.rand(6),
            'ActualTCPForce': np.random.rand(6)
        }

class MockEnv:
    """Mock environment for testing"""
    def __init__(self):
        self.realsense = MockRealsense()
        self.robot = MockRobot()
        self.replay_buffer = MockReplayBuffer()

    def start(self, wait=True):
        self.robot.start(wait)
        print("✓ Mock environment started")

    def stop(self, wait=True):
        self.robot.stop(wait)
        print("✓ Mock environment stopped")

    def get_obs(self):
        # Simulate get_obs
        obs = {}

        # Add camera observations
        realsense_data = self.realsense.get(k=2)
        for cam_idx, data in realsense_data.items():
            obs[f'camera_{cam_idx}'] = data['color']

        # Add robot observations
        robot_data = self.robot.get_all_state()
        obs.update({
            'robot_eef_pose': robot_data['ActualTCPPose'],
            'robot_eef_pose_vel': robot_data['ActualTCPSpeed'],
            'robot_joint': robot_data['ActualQ'],
            'robot_joint_vel': robot_data['ActualQd'],
            'robot_tcp_force': robot_data['ActualTCPForce'],
            'timestamp': np.array([time.time(), time.time()])
        })

        return obs

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

class MockReplayBuffer:
    def __init__(self):
        self.n_episodes = 0

def test_full_mock_environment():
    """Test full mock environment"""
    print("Testing full mock environment...")

    try:
        with SharedMemoryManager() as shm_manager:
            # Test SmallArm
            from diffusion_policy.real_world.small_arm_force import SmallArm
            with SmallArm(shm_manager=shm_manager, frequency=10) as small_arm:
                print("✓ SmallArm working")

                # Test MockEnv
                with MockEnv() as env:
                    print("✓ Mock environment working")

                    # Test data flow
                    for i in range(3):
                        # Get observations
                        obs = env.get_obs()
                        print(f"✓ Got observation {i+1}: cameras={len([k for k in obs.keys() if k.startswith('camera_')])}, robot_data={len([k for k in obs.keys() if not k.startswith('camera_')])}")

                        # Get SmallArm data
                        joint_state = small_arm.get_joint_state()
                        print(f"✓ SmallArm joints: {joint_state[:6]}")

                        time.sleep(0.1)

                    print("✅ Full mock environment test passed!")
                    return True

    except Exception as e:
        print(f"❌ Mock environment test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_full_mock_environment()