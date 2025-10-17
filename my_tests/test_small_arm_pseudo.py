#!/usr/bin/env python3
"""
Simple test script to verify SmallArm pseudo data generation
"""
import time
import numpy as np
from multiprocessing.managers import SharedMemoryManager
from diffusion_policy.real_world.small_arm_force import SmallArm

def test_small_arm_pseudo_data():
    """Test SmallArm pseudo data generation"""
    print("Testing SmallArm pseudo data generation...")

    with SharedMemoryManager() as shm_manager:
        with SmallArm(shm_manager=shm_manager, frequency=10) as small_arm:
            print("✓ SmallArm initialized in pseudo mode")

            # Wait for initialization
            time.sleep(0.1)

            # Get a few data points
            data_points = []
            for i in range(5):
                state = small_arm.get_joint_state()
                data_points.append(state)
                print(f"Data point {i+1}: joints={state[:6]}, gripper={state[6]:.3f}")
                time.sleep(0.1)

            # Verify data structure
            assert len(data_points) == 5, "Should have 5 data points"
            for i, data in enumerate(data_points):
                assert len(data) == 7, f"Data point {i} should have 7 values"
                assert 0.0 <= data[6] <= 1.0, f"Gripper value {data[6]} should be in [0,1]"

            # Check that data varies slightly (due to noise)
            first_point = data_points[0]
            last_point = data_points[-1]
            joint_diff = np.abs(first_point[:6] - last_point[:6])
            gripper_diff = abs(first_point[6] - last_point[6])

            print(f"Joint angle variation: max={joint_diff.max():.4f} rad")
            print(f"Gripper variation: {gripper_diff:.4f}")

            # Should have some variation due to noise
            assert joint_diff.max() > 0.001, "Joint angles should vary due to noise"
            assert gripper_diff > 0.001, "Gripper should vary due to noise"

            print("✓ All tests passed! SmallArm pseudo data generation working correctly.")

if __name__ == "__main__":
    test_small_arm_pseudo_data()