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
            current_feedback_queue=None,  # 新增：接收关节电流的队列
            ):
        """
        Continuously listen to small arm joint angles and gripper state.
        Assumes input is 7 values: 6 joint angles + 1 gripper.
        可选：接收来自UR机械臂的关节电流反馈
        """
        super().__init__()
        self.frequency = frequency
        self.dtype = dtype
        self.current_feedback_queue = current_feedback_queue

        # 伪数据模式：生成稳定的基准值 + 小幅噪声
        self.is_pseudo_mode = True  # 标记为伪数据模式
        
        # 基准关节角度（全部设置为0）
        self.base_joints = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=dtype)
        self.base_gripper = np.array([0.0], dtype=dtype)  # 夹爪关闭
        
        # 噪声参数（禁用所有噪声和变化）
        self.joint_noise_amplitude = 0.0  # 关节角度噪声幅度 (弧度) - 设为0
        self.gripper_noise_amplitude = 0.0  # 夹爪噪声幅度 - 设为0
        
        # 缓慢变化的参数（禁用缓慢移动）
        self.slow_variation_freq = 0.0  # 慢速变化频率 (Hz) - 设为0
        self.slow_variation_amplitude = 0.0  # 慢速变化幅度 - 设为0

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
        
        # 存储最新的关节电流
        self.latest_joint_currents = None
        self.latest_current_timestamp = None

    def get_joint_state(self):
        state = self.ring_buffer.get()
        return state['joint_angles']
    
    def get_latest_joint_currents(self):
        """获取最新的关节电流数据（如果有）"""
        return self.latest_joint_currents, self.latest_current_timestamp
    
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
        # 初始化时间戳
        start_time = time.time()
        
        # 初始化第一个数据点
        joint_angles = np.concatenate([self.base_joints, self.base_gripper])
        self.ring_buffer.put({
            'joint_angles': joint_angles,
            'receive_timestamp': np.float32(time.time())  # type: ignore
        })
        self.ready_event.set()

        while not self.stop_event.is_set():
            current_time = time.time()
            elapsed_time = current_time - start_time
            
            # 检查是否有关节电流反馈
            if self.current_feedback_queue is not None:
                try:
                    # 非阻塞获取电流数据
                    while not self.current_feedback_queue.empty():
                        current_data = self.current_feedback_queue.get_nowait()
                        self.latest_joint_currents = current_data['joint_currents']
                        self.latest_current_timestamp = current_data['timestamp']
                        # 可以在这里使用电流数据进行处理
                        # 例如：打印、记录或用于控制算法
                except:
                    pass
            
            if self.is_pseudo_mode:
                # 生成全0动作（无噪声、无变化）
                # 所有关节角度和夹爪都保持为0
                joint_angles = np.zeros(7, dtype=self.dtype)
            else:
                # 非伪数据模式也返回全0
                joint_angles = np.zeros(7, dtype=self.dtype)
            
            # 放入ring buffer
            self.ring_buffer.put({
                'joint_angles': joint_angles,
                'receive_timestamp': np.float32(current_time)  # type: ignore
            })
            
            # 按照指定频率休眠
            time.sleep(1/self.frequency)