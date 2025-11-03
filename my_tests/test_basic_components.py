#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simplified test script for robot force system without GUI dependencies
"""
import time
import numpy as np
from multiprocessing.managers import SharedMemoryManager

def test_basic_components():
    """Test basic components without GUI"""
    print("Testing basic components...")

    try:
        # Test SmallArm pseudo data generation
        from diffusion_policy.real_world.small_arm_force import SmallArm

        print("✓ SmallArm import successful")

        with SharedMemoryManager() as shm_manager:
            with SmallArm(shm_manager=shm_manager, frequency=10) as small_arm:
                print("✓ SmallArm initialized")

                # Test getting joint state
                joint_state = small_arm.get_joint_state()
                print(f"✓ Joint state shape: {joint_state.shape}, values: {joint_state}")

                # Test joint currents (should be None initially)
                currents, timestamp = small_arm.get_latest_joint_currents()
                print(f"✓ Joint currents: {currents}, timestamp: {timestamp}")

                time.sleep(1)  # Let it run for a bit
                print("✓ SmallArm test completed successfully")

    except Exception as e:
        print(f"✗ SmallArm test failed: {e}")
        return False

    # Test basic imports
    try:
        from diffusion_policy.real_world.rtde_interpolation_controller_force_1029 import RTDEInterpolationController
        print("✓ RTDE controller import successful")
    except Exception as e:
        print(f"✗ RTDE controller import failed: {e}")

    try:
        from diffusion_policy.real_world.my_real_env_force import RealEnv
        print("✓ RealEnv import successful")
    except Exception as e:
        print(f"✗ RealEnv import failed: {e}")

    print("Basic component tests completed!")
    return True

if __name__ == "__main__":
    test_basic_components()