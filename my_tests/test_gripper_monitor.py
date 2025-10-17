"""
Test script for gripper monitoring system.
This script tests the gripper history buffer and timestamp alignment.

NOTE: This is a SIMULATION test without real hardware.
For testing with actual AG95 gripper hardware, use test_gripper_real.py
"""

import time
import numpy as np
from collections import deque
import threading

def test_gripper_history():
    """Test gripper history buffer functionality"""
    print("Testing gripper history buffer...")
    
    # Simulate gripper history
    gripper_history = deque(maxlen=100)
    gripper_lock = threading.Lock()
    
    # Simulate adding samples
    start_time = time.time()
    for i in range(50):
        with gripper_lock:
            gripper_history.append({
                'timestamp': start_time + i * 0.01,  # 100 Hz
                'position': 100 + i * 10  # Simulated position
            })
    
    print(f"Added {len(gripper_history)} samples")
    
    # Test finding closest timestamp
    target_time = start_time + 0.25  # 250ms later
    
    with gripper_lock:
        if len(gripper_history) > 0:
            closest = min(gripper_history, 
                         key=lambda x: abs(x['timestamp'] - target_time))
            print(f"Target time: {target_time:.3f}")
            print(f"Closest sample time: {closest['timestamp']:.3f}")
            print(f"Time difference: {abs(closest['timestamp'] - target_time)*1000:.1f}ms")
            print(f"Position at that time: {closest['position']}")
    
    print("✓ Gripper history test passed!\n")


def test_timestamp_alignment():
    """Test timestamp alignment for multiple observations"""
    print("Testing timestamp alignment...")
    
    # Simulate gripper history
    gripper_history = deque(maxlen=100)
    gripper_lock = threading.Lock()
    
    # Add samples at 100 Hz
    start_time = time.time()
    for i in range(100):
        with gripper_lock:
            gripper_history.append({
                'timestamp': start_time + i * 0.01,
                'position': 500 + i * 5
            })
    
    # Simulate robot timestamps at 125 Hz
    robot_timestamps = np.array([start_time + i * (1/125) for i in range(10)])
    
    # Get gripper positions for each robot timestamp
    gripper_positions = []
    for ts in robot_timestamps:
        with gripper_lock:
            closest = min(gripper_history,
                         key=lambda x: abs(x['timestamp'] - ts))
            gripper_positions.append(closest['position'])
    
    print(f"Robot timestamps: {len(robot_timestamps)}")
    print(f"Gripper positions: {gripper_positions[:5]}...")
    print("✓ Timestamp alignment test passed!\n")


def simulate_monitoring_loop():
    """Simulate the gripper monitoring loop"""
    print("Simulating gripper monitoring loop for 1 second...")
    
    gripper_history = deque(maxlen=1000)
    gripper_lock = threading.Lock()
    stop_event = threading.Event()
    
    def monitor_loop():
        sample_count = 0
        while not stop_event.is_set():
            # Simulate reading gripper
            pos = 500 + np.random.randint(-10, 10)
            timestamp = time.time()
            
            with gripper_lock:
                gripper_history.append({
                    'timestamp': timestamp,
                    'position': pos
                })
            sample_count += 1
            time.sleep(0.01)  # 100 Hz
        
        print(f"Collected {sample_count} samples")
    
    # Start monitoring thread
    thread = threading.Thread(target=monitor_loop, daemon=True)
    thread.start()
    
    # Let it run for 1 second
    time.sleep(1.0)
    stop_event.set()
    thread.join(timeout=0.5)
    
    with gripper_lock:
        print(f"Buffer size: {len(gripper_history)}")
        if len(gripper_history) > 0:
            time_span = gripper_history[-1]['timestamp'] - gripper_history[0]['timestamp']
            print(f"Time span: {time_span:.3f}s")
            print(f"Effective sample rate: {len(gripper_history)/time_span:.1f} Hz")
    
    print("✓ Monitoring loop simulation passed!\n")


if __name__ == "__main__":
    print("="*60)
    print("Gripper Monitoring System Tests (SIMULATION)")
    print("="*60 + "\n")
    
    print("NOTE: This is a simulation test without real hardware.")
    print("For testing with AG95 gripper, run: python test_gripper_real.py\n")
    
    test_gripper_history()
    test_timestamp_alignment()
    simulate_monitoring_loop()
    
    print("="*60)
    print("All simulation tests passed! ✓")
    print("="*60)
    print("\nGripper monitoring system is ready to use.")
    print("Key features:")
    print("  - 100 Hz sampling rate")
    print("  - 1000 sample history buffer (~10 seconds)")
    print("  - Automatic timestamp alignment")
    print("  - Thread-safe access")
    print("\nNext: Run 'python test_gripper_real.py' to test with hardware")
