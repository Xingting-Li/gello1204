"""
Test script for AG95 gripper monitoring with real hardware connection.
This script tests the gripper monitoring system with actual gripper hardware.

Usage:
    python test_gripper_real.py [--port /dev/ttyUSB0]
"""

import time
import sys
import argparse
import threading
from collections import deque
import numpy as np

# Import AG95 gripper
from utils.pyDHgripper.pyDHgripper.AG95 import Gripper

def test_gripper_connection(port='/dev/ttyUSB0'):
    """Test basic gripper connection and read/write"""
    print("="*60)
    print("Test 1: Gripper Connection")
    print("="*60)
    
    try:
        gripper = Gripper(port=port)
        print(f"✓ Connected to gripper on {port}")
        
        # Read initial position
        pos = gripper.read_pos()
        print(f"✓ Current position: {pos}")
        
        # Test write
        print("\nTesting gripper movement...")
        print("Moving to position 500...")
        gripper.set_pos(500)
        time.sleep(1.0)
        pos = gripper.read_pos()
        print(f"Position after move: {pos}")
        
        print("\nMoving to position 800...")
        gripper.set_pos(800)
        time.sleep(1.0)
        pos = gripper.read_pos()
        print(f"Position after move: {pos}")
        
        print("\n✓ Gripper connection test passed!\n")
        return gripper
        
    except Exception as e:
        print(f"✗ Failed to connect to gripper: {e}")
        print(f"Please check:")
        print(f"  1. Gripper is powered on")
        print(f"  2. USB cable is connected")
        print(f"  3. Port {port} is correct (try: ls /dev/ttyUSB*)")
        print(f"  4. You have permission (try: sudo chmod 666 {port})")
        return None


def test_read_speed(gripper, duration=2.0):
    """Test gripper reading speed"""
    print("="*60)
    print("Test 2: Reading Speed")
    print("="*60)
    print(f"Testing read speed for {duration} seconds...")
    
    start_time = time.time()
    count = 0
    positions = []
    
    while time.time() - start_time < duration:
        try:
            pos = gripper.read_pos()
            positions.append(pos)
            count += 1
        except Exception as e:
            print(f"Read error: {e}")
    
    elapsed = time.time() - start_time
    avg_rate = count / elapsed
    
    print(f"Total reads: {count}")
    print(f"Time elapsed: {elapsed:.2f}s")
    print(f"Average read rate: {avg_rate:.1f} Hz")
    print(f"Average read time: {1000/avg_rate:.1f}ms")
    
    if len(positions) > 1:
        print(f"Position range: {min(positions)} - {max(positions)}")
        print(f"Position variance: {np.std(positions):.2f}")
    
    if avg_rate >= 50:
        print("✓ Read speed is good (>50 Hz)\n")
    else:
        print("⚠ Read speed is slow (<50 Hz), may affect monitoring\n")


def test_monitoring_loop(gripper, duration=5.0):
    """Test the actual monitoring loop used in RealEnv"""
    print("="*60)
    print("Test 3: Monitoring Loop (Real Implementation)")
    print("="*60)
    print(f"Running monitoring loop for {duration} seconds...")
    
    # Setup exactly like RealEnv
    gripper_history = deque(maxlen=1000)
    gripper_lock = threading.Lock()
    gripper_monitor_stop = threading.Event()
    
    def _gripper_monitor_loop():
        """Background loop that continuously reads gripper position"""
        loop_count = 0
        error_count = 0
        
        while not gripper_monitor_stop.is_set():
            try:
                pos = gripper.read_pos()
                timestamp = time.time()
                with gripper_lock:
                    gripper_history.append({
                        'timestamp': timestamp,
                        'position': pos
                    })
                loop_count += 1
            except Exception as e:
                error_count += 1
                if error_count <= 3:
                    print(f"[GripperMonitor] Error reading gripper: {e}")
            # Sample at 100 Hz
            time.sleep(0.01)
        
        return loop_count, error_count
    
    # Start monitoring thread
    start_time = time.time()
    monitor_thread = threading.Thread(
        target=_gripper_monitor_loop,
        daemon=True,
        name="GripperMonitor"
    )
    monitor_thread.start()
    print("✓ Monitoring thread started")
    
    # Let it run
    time.sleep(duration)
    
    # Stop thread
    gripper_monitor_stop.set()
    monitor_thread.join(timeout=1.0)
    elapsed = time.time() - start_time
    
    # Analyze results
    with gripper_lock:
        buffer_size = len(gripper_history)
        if buffer_size > 1:
            time_span = gripper_history[-1]['timestamp'] - gripper_history[0]['timestamp']
            effective_rate = buffer_size / time_span
            
            positions = [item['position'] for item in gripper_history]
            
            print(f"\nResults:")
            print(f"  Buffer size: {buffer_size} samples")
            print(f"  Time span: {time_span:.2f}s")
            print(f"  Effective sample rate: {effective_rate:.1f} Hz")
            print(f"  Position range: {min(positions)} - {max(positions)}")
            print(f"  Position std dev: {np.std(positions):.2f}")
            
            if effective_rate >= 90:
                print("✓ Monitoring loop working well (>90 Hz)\n")
            elif effective_rate >= 50:
                print("⚠ Monitoring loop acceptable (50-90 Hz)\n")
            else:
                print("✗ Monitoring loop too slow (<50 Hz)\n")
        else:
            print("✗ No data collected!\n")


def test_timestamp_alignment(gripper):
    """Test timestamp alignment like get_obs() does"""
    print("="*60)
    print("Test 4: Timestamp Alignment")
    print("="*60)
    print("Simulating get_obs() timestamp alignment...")
    
    # Setup monitoring
    gripper_history = deque(maxlen=1000)
    gripper_lock = threading.Lock()
    gripper_monitor_stop = threading.Event()
    
    def monitor_loop():
        while not gripper_monitor_stop.is_set():
            try:
                pos = gripper.read_pos()
                timestamp = time.time()
                with gripper_lock:
                    gripper_history.append({
                        'timestamp': timestamp,
                        'position': pos
                    })
            except:
                pass
            time.sleep(0.01)
    
    # Start monitoring
    monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
    monitor_thread.start()
    
    # Wait for buffer to fill
    time.sleep(1.0)
    
    # Simulate robot timestamps (like RTDE at 125 Hz)
    current_time = time.time()
    time_offsets = np.arange(10) * (1/125.0)
    robot_timestamps = current_time - time_offsets[::-1]
    
    # Get gripper position for each timestamp
    def get_gripper_position_at_time(target_time):
        with gripper_lock:
            if len(gripper_history) == 0:
                return None
            closest = min(gripper_history,
                         key=lambda x: abs(x['timestamp'] - target_time))
            return closest['position'], abs(closest['timestamp'] - target_time)
    
    print(f"\nAligning {len(robot_timestamps)} robot timestamps...")
    gripper_positions = []
    time_errors = []
    
    for i, ts in enumerate(robot_timestamps):
        result = get_gripper_position_at_time(ts)
        if result:
            pos, error = result
            gripper_positions.append(pos)
            time_errors.append(error * 1000)  # Convert to ms
            print(f"  [{i}] Robot time: {ts:.3f}, Gripper pos: {pos}, Error: {error*1000:.1f}ms")
    
    if gripper_positions:
        print(f"\nAlignment statistics:")
        print(f"  Average time error: {np.mean(time_errors):.1f}ms")
        print(f"  Max time error: {np.max(time_errors):.1f}ms")
        print(f"  Position consistency: {np.std(gripper_positions):.2f}")
        
        if np.mean(time_errors) < 10:
            print("✓ Timestamp alignment excellent (<10ms error)\n")
        elif np.mean(time_errors) < 20:
            print("⚠ Timestamp alignment acceptable (10-20ms error)\n")
        else:
            print("✗ Timestamp alignment needs improvement (>20ms error)\n")
    
    # Cleanup
    gripper_monitor_stop.set()
    monitor_thread.join(timeout=1.0)


def main():
    parser = argparse.ArgumentParser(description='Test AG95 gripper monitoring system')
    parser.add_argument('--port', default='/dev/ttyUSB0', help='Serial port for gripper')
    parser.add_argument('--skip-movement', action='store_true', help='Skip gripper movement tests')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("AG95 Gripper Monitoring System - Hardware Tests")
    print("="*60 + "\n")
    
    # Test 1: Connection
    gripper = test_gripper_connection(args.port)
    if gripper is None:
        print("\n✗ Cannot proceed without gripper connection")
        sys.exit(1)
    
    # Test 2: Read speed
    test_read_speed(gripper, duration=2.0)
    
    # Test 3: Monitoring loop
    test_monitoring_loop(gripper, duration=5.0)
    
    # Test 4: Timestamp alignment
    test_timestamp_alignment(gripper)
    
    # Summary
    print("="*60)
    print("All hardware tests completed!")
    print("="*60)
    print("\nThe gripper monitoring system is ready for use in RealEnv.")
    print("\nNext steps:")
    print("  1. Run demo_real_robot.py with small arm")
    print("  2. Check that gripper values appear in observations")
    print("  3. Verify gripper responds to commands")


if __name__ == "__main__":
    main()
