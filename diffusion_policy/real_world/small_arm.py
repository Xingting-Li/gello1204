import multiprocessing as mp
import numpy as np
import time
from diffusion_policy.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer

class SmallArm(mp.Process):
    def __init__(self, 
            shm_manager, 
            get_max_k=30, 
            frequency=200,
            dtype=np.float32,
            ):
        """
        Continuously listen to small arm joint angles and gripper state.
        Assumes input is 7 values: 6 joint angles + 1 gripper.
        """
        super().__init__()
        self.frequency = frequency
        self.dtype = dtype

        # Example data: 6 joints + 1 gripper
        example = {
            'joint_angles': np.zeros((7,), dtype=dtype),
            'receive_timestamp': np.float32(time.time())
        }
        ring_buffer = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=shm_manager, 
            examples=example,
            get_max_k=get_max_k,
            get_time_budget=0.2,
            put_desired_frequency=frequency
        )

        self.ready_event = mp.Event()
        self.stop_event = mp.Event()
        self.ring_buffer = ring_buffer

    def get_joint_state(self):
        state = self.ring_buffer.get()
        return state['joint_angles']
    
    def start(self, wait=True):
        super().start()
        if wait:
            self.ready_event.wait()
    
    def stop(self, wait=True):
        self.stop_event.set()
        if wait:
            self.join()
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def run(self):
        # Simulate or listen to small arm input
        # Replace with actual input method (e.g., serial, socket)
        joint_angles = np.zeros((7,), dtype=self.dtype)
        self.ring_buffer.put({
            'joint_angles': joint_angles,
            'receive_timestamp': np.float32(time.time())  # type: ignore
        })
        self.ready_event.set()

        while not self.stop_event.is_set():
            # Update joint_angles from your small arm input
            # For example: joint_angles = get_from_serial() or similar
            # Here, simulate random for demo
            joint_angles = np.random.rand(7) * 2 * np.pi - np.pi  # Example
            self.ring_buffer.put({
                'joint_angles': joint_angles,
                'receive_timestamp': np.float32(time.time())  # type: ignore
            })
            time.sleep(1/self.frequency)