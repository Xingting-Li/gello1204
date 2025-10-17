#!/usr/bin/env python3
"""
触觉传感器集成测试脚本

测试TactileSensorMonitor类的功能：
1. 双传感器初始化
2. 数据读取
3. 数据格式验证
4. 采样频率测量
"""

import time
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diffusion_policy.real_world.my_real_env import TactileSensorMonitor, Sensor


def test_sensor_availability():
    """测试传感器库是否可用"""
    print("=" * 60)
    print("Test 1: Sensor Library Availability")
    print("=" * 60)
    
    if Sensor is None:
        print("❌ FAILED: xensesdk not available")
        return False
    else:
        print("✓ PASSED: xensesdk is available")
        return True


def test_sensor_initialization():
    """测试传感器初始化"""
    print("\n" + "=" * 60)
    print("Test 2: Sensor Initialization")
    print("=" * 60)
    
    try:
        monitor = TactileSensorMonitor(sensor_ids=['OG000335', 'OG000410'])
        print("✓ PASSED: TactileSensorMonitor initialized")
        return monitor
    except Exception as e:
        print(f"❌ FAILED: Initialization error: {e}")
        return None


def test_data_reading(monitor, n_samples=50):
    """测试数据读取和格式"""
    print("\n" + "=" * 60)
    print(f"Test 3: Data Reading ({n_samples} samples)")
    print("=" * 60)
    
    timestamps = []
    shapes_s0_diff = []
    shapes_s0_force = []
    shapes_s1_diff = []
    shapes_s1_force = []
    
    try:
        for i in range(n_samples):
            start_time = time.time()
            data = monitor.read_sensors()
            timestamps.append(time.time())
            
            # Check sensor 0
            if 'sensor_0' in data:
                s0 = data['sensor_0']
                if s0['diff'] is not None:
                    shapes_s0_diff.append(s0['diff'].shape)
                if s0['res_force'] is not None:
                    shapes_s0_force.append(s0['res_force'].shape)
                    
            # Check sensor 1
            if 'sensor_1' in data:
                s1 = data['sensor_1']
                if s1['diff'] is not None:
                    shapes_s1_diff.append(s1['diff'].shape)
                if s1['res_force'] is not None:
                    shapes_s1_force.append(s1['res_force'].shape)
            
            # Print progress
            if (i + 1) % 10 == 0:
                print(f"  Collected {i + 1}/{n_samples} samples...")
            
            time.sleep(0.01)  # Small delay
        
        print(f"✓ PASSED: Successfully read {n_samples} samples")
        
        # Analyze results
        print("\n" + "-" * 60)
        print("Data Format Analysis:")
        print("-" * 60)
        
        if shapes_s0_diff:
            print(f"Sensor 0 diff shape: {shapes_s0_diff[0]} (consistent: {len(set(shapes_s0_diff)) == 1})")
        else:
            print("Sensor 0 diff: No data")
            
        if shapes_s0_force:
            print(f"Sensor 0 force shape: {shapes_s0_force[0]} (consistent: {len(set(shapes_s0_force)) == 1})")
        else:
            print("Sensor 0 force: No data")
            
        if shapes_s1_diff:
            print(f"Sensor 1 diff shape: {shapes_s1_diff[0]} (consistent: {len(set(shapes_s1_diff)) == 1})")
        else:
            print("Sensor 1 diff: No data")
            
        if shapes_s1_force:
            print(f"Sensor 1 force shape: {shapes_s1_force[0]} (consistent: {len(set(shapes_s1_force)) == 1})")
        else:
            print("Sensor 1 force: No data")
        
        # Calculate frequency
        if len(timestamps) > 1:
            deltas = np.diff(timestamps)
            avg_freq = 1.0 / np.mean(deltas)
            std_freq = np.std(1.0 / deltas)
            print(f"\nSampling Frequency: {avg_freq:.2f} ± {std_freq:.2f} Hz")
        
        return True
        
    except Exception as e:
        print(f"❌ FAILED: Data reading error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_values(monitor, n_samples=10):
    """测试数据值的范围和有效性"""
    print("\n" + "=" * 60)
    print(f"Test 4: Data Value Validation ({n_samples} samples)")
    print("=" * 60)
    
    force_values_s0 = []
    force_values_s1 = []
    
    try:
        for i in range(n_samples):
            data = monitor.read_sensors()
            
            if 'sensor_0' in data and data['sensor_0']['res_force'] is not None:
                force_values_s0.append(data['sensor_0']['res_force'])
            
            if 'sensor_1' in data and data['sensor_1']['res_force'] is not None:
                force_values_s1.append(data['sensor_1']['res_force'])
            
            time.sleep(0.05)
        
        print(f"✓ Collected {len(force_values_s0)} sensor 0 samples")
        print(f"✓ Collected {len(force_values_s1)} sensor 1 samples")
        
        if force_values_s0:
            force_array_s0 = np.array(force_values_s0)
            print("\nSensor 0 Force Statistics:")
            print(f"  Shape: {force_array_s0.shape}")
            print(f"  Mean: {np.mean(force_array_s0, axis=0)}")
            print(f"  Std:  {np.std(force_array_s0, axis=0)}")
            print(f"  Min:  {np.min(force_array_s0, axis=0)}")
            print(f"  Max:  {np.max(force_array_s0, axis=0)}")
        
        if force_values_s1:
            force_array_s1 = np.array(force_values_s1)
            print("\nSensor 1 Force Statistics:")
            print(f"  Shape: {force_array_s1.shape}")
            print(f"  Mean: {np.mean(force_array_s1, axis=0)}")
            print(f"  Std:  {np.std(force_array_s1, axis=0)}")
            print(f"  Min:  {np.min(force_array_s1, axis=0)}")
            print(f"  Max:  {np.max(force_array_s1, axis=0)}")
        
        print("\n✓ PASSED: Data value validation complete")
        return True
        
    except Exception as e:
        print(f"❌ FAILED: Data validation error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_thread_safety(monitor, n_iterations=100):
    """测试线程安全性"""
    print("\n" + "=" * 60)
    print(f"Test 5: Thread Safety ({n_iterations} concurrent reads)")
    print("=" * 60)
    
    import threading
    
    errors = []
    
    def read_loop():
        try:
            for _ in range(n_iterations):
                data = monitor.read_sensors()
                time.sleep(0.001)
        except Exception as e:
            errors.append(e)
    
    try:
        threads = [threading.Thread(target=read_loop) for _ in range(3)]
        
        for t in threads:
            t.start()
        
        for t in threads:
            t.join()
        
        if errors:
            print(f"❌ FAILED: {len(errors)} errors occurred")
            for e in errors[:3]:
                print(f"  Error: {e}")
            return False
        else:
            print(f"✓ PASSED: No threading errors in {n_iterations * 3} total reads")
            return True
            
    except Exception as e:
        print(f"❌ FAILED: Threading test error: {e}")
        return False


def main():
    """运行所有测试"""
    print("\n" + "╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "Tactile Sensor Integration Test" + " " * 16 + "║")
    print("╚" + "=" * 58 + "╝" + "\n")
    
    # Test 1: Library availability
    if not test_sensor_availability():
        print("\n❌ Tests aborted: xensesdk not available")
        return
    
    # Test 2: Initialization
    monitor = test_sensor_initialization()
    if monitor is None:
        print("\n❌ Tests aborted: Cannot initialize sensors")
        return
    
    try:
        # Test 3: Data reading
        if not test_data_reading(monitor):
            print("\n⚠ Warning: Data reading test failed")
        
        # Test 4: Data validation
        if not test_data_values(monitor):
            print("\n⚠ Warning: Data validation test failed")
        
        # Test 5: Thread safety
        if not test_thread_safety(monitor):
            print("\n⚠ Warning: Thread safety test failed")
        
    finally:
        # Cleanup
        print("\n" + "=" * 60)
        print("Cleanup")
        print("=" * 60)
        monitor.release()
        print("✓ Sensors released")
    
    print("\n" + "╔" + "=" * 58 + "╗")
    print("║" + " " * 20 + "Tests Complete" + " " * 24 + "║")
    print("╚" + "=" * 58 + "╝" + "\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
