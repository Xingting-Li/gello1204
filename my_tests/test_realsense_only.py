#!/usr/bin/env python3
"""Test RealSense cameras only"""
import time
from multiprocessing.managers import SharedMemoryManager
from diffusion_policy.real_world.multi_realsense import MultiRealsense

print("Testing RealSense camera initialization...")
print("=" * 60)

with SharedMemoryManager() as shm_manager:
    print("1. Creating MultiRealsense object...")
    realsense = MultiRealsense(
        serial_numbers=None,  # Auto-detect
        shm_manager=shm_manager,
        resolution=(640, 480),
        capture_fps=30,
        put_fps=None,
        enable_color=True,
        enable_depth=False,
        enable_infrared=False,
        verbose=True
    )
    
    print("2. Starting RealSense (wait=False)...")
    realsense.start(wait=False)
    
    print("3. Checking is_ready status...")
    for i in range(10):
        time.sleep(1)
        status = realsense.is_ready
        print(f"   Iteration {i+1}: is_ready = {status}")
        if status:
            print("✅ RealSense cameras are ready!")
            break
    else:
        print("❌ RealSense cameras did not become ready after 10 seconds")
        print("   Checking individual camera status...")
        for serial, camera in realsense.cameras.items():
            print(f"   Camera {serial}: is_ready = {camera.is_ready}")
    
    print("\n4. Calling start_wait() with 5s timeout...")
    import threading
    wait_thread = threading.Thread(target=realsense.start_wait)
    wait_thread.start()
    wait_thread.join(timeout=5)
    
    if wait_thread.is_alive():
        print("❌ start_wait() is still blocking after 5 seconds!")
    else:
        print("✅ start_wait() completed successfully!")
    
    print("\n5. Stopping RealSense...")
    realsense.stop()
    print("✅ Test completed!")
