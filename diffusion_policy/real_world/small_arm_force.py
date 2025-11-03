import multiprocessing as mp
import numpy as np
import time
import glob
from diffusion_policy.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer

class SmallArm(mp.Process):
    def __init__(self, 
            shm_manager, 
            get_max_k=30, 
            frequency=200,
            dtype=np.float32,
            current_feedback_queue=None,  # 接收关节电流的队列（从RealEnv传递过来）
            use_gello=False,  # 是否使用 GELLO 设备
            gello_port=None,  # GELLO 设备端口，None 表示使用固定配置
            ):
        """
        Continuously listen to small arm joint angles and gripper state.
        Assumes input is 7 values: 6 joint angles + 1 gripper.
        
        职责：
        1. 从GELLO读取关节角度和夹爪值
        2. 接收来自RealEnv的关节电流反馈（用于监控）
        3. 通过共享内存传递数据给主进程
        
        Args:
            use_gello: 是否使用 GELLO 设备读取关节角度
            gello_port: GELLO 设备端口，None 表示使用固定配置
            current_feedback_queue: 接收UR关节电流的队列（从RealEnv传来）
        """
        super().__init__()
        self.frequency = frequency
        self.dtype = dtype
        self.current_feedback_queue = current_feedback_queue
        self.use_gello = use_gello

        # GELLO 相关初始化
        self.gello_agent = None
        self.gello_control_agent = None
        self.gello_port = gello_port
        self.gello_control_port = None
        if use_gello:
            try:
                from gello_software.gello.agents.gello_agent import GelloAgent
                self.GelloAgent = GelloAgent
                
                # 手动指定 GELLO 端口：使用 serial/by-id 路径
                if gello_port is None:
                    # 固定使用 USB0 对应的 serial/by-id 路径读取 GELLO 数据
                    # USB0 -> usb-FTDI_FT232R_USB_UART_A50285BI-if00-port0
                    self.gello_control_port = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A50285BI-if00-port0"
                    
                    # 检查端口是否存在
                    import os
                    if not os.path.exists(self.gello_control_port):
                        print(f"警告: {self.gello_control_port} 不存在，将使用伪数据模式")
                        print(f"提示: 这个路径对应 /dev/ttyUSB0")
                        self.use_gello = False
                    else:
                        print(f"使用固定端口配置:")
                        print(f"  GELLO端口: {self.gello_control_port}")
                        print(f"  (对应 /dev/ttyUSB0，读取6个关节+夹爪)")
                else:
                    # 如果指定了端口，使用指定的端口
                    self.gello_control_port = gello_port
                
                # GELLO 到 UR 的符号映射和偏移（与 control_ur_with_gello3.py 保持一致）
                self.joint_signs = np.array([1, 1, 1, 1, 1, 1], dtype=dtype)
                # 根据 control_ur_with_gello3.py: 使用与该脚本相同的偏移（度）
                self.joint_offsets = np.array([-360, -180, -180, -180, -270, 0], dtype=dtype)  # 度
            except ImportError:
                print("警告: gello 库未安装，将使用伪数据模式")
                self.use_gello = False

        # 伪数据模式：生成稳定的基准值（如果没有GELLO）
        self.is_pseudo_mode = not use_gello
        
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
        
        # 存储最新的关节电流（从RealEnv传来）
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

    def _get_gello_joint_angles(self) -> tuple[np.ndarray, float]:
        """
        从 GELLO 设备获取关节角度和夹爪值（从同一个端口读取7个值：6个关节+1个夹爪）
        并应用符号转换，使其匹配 UR 机械臂的坐标系
        
        Returns:
            (6个关节的角度数组（弧度），夹爪值（0-1）)，已转换为 UR 坐标系
        """
        ur_joints = np.zeros(6, dtype=self.dtype)
        gripper_val = 0.0
        
        # 从 GELLO 读取数据（包括6个关节+夹爪）
        if self.gello_control_agent is not None:
            try:
                obs = {}
                joint_angles = self.gello_control_agent.act(obs)
                
                # 前6个值是关节角度
                if len(joint_angles) >= 6:
                    gello_joints = joint_angles[:6].astype(self.dtype)
                    # 应用符号转换和偏移
                    ur_joints = gello_joints * self.joint_signs + np.radians(self.joint_offsets).astype(self.dtype)
                
                # 第7个值是夹爪
                if len(joint_angles) > 6:
                    raw_gripper = float(joint_angles[6])
                    # GELLO Agent 已经返回归一化的夹爪值 [0,1]，无需再次归一化
                    gripper_val = np.clip(raw_gripper, 0.0, 1.0)
                    
            except Exception as e:
                print(f"[SmallArm] 获取 GELLO 数据失败: {e}")
        
        return ur_joints, gripper_val

    def run(self):
        """
        SmallArm的主循环：只负责从GELLO读取数据并通过共享内存传给主进程
        职责：
        1. 读取GELLO关节角度和夹爪值
        2. 接收来自RealEnv的关节电流反馈（用于监控）
        3. 通过ring buffer传递数据
        """
        start_time = time.time()
        
        # 初始化 GELLO 设备（在子进程中）
        if self.use_gello and hasattr(self, 'GelloAgent'):
            try:
                if self.gello_control_port is not None:
                    print(f"[SmallArm] 正在初始化 GELLO 设备 ({self.gello_control_port})...")
                    self.gello_control_agent = self.GelloAgent(port=self.gello_control_port)
                    print("[SmallArm] GELLO 设备初始化成功！")
                
                if self.gello_control_agent is None:
                    raise RuntimeError("没有成功初始化 GELLO 设备")
                    
            except Exception as e:
                print(f"[SmallArm] GELLO 设备初始化失败: {e}，将使用伪数据模式")
                self.use_gello = False
                self.is_pseudo_mode = True
        
        # 初始化第一个数据点
        if self.use_gello:
            try:
                ur_joints, gripper_val = self._get_gello_joint_angles()
                joint_angles = np.concatenate([ur_joints, [gripper_val]])
            except:
                joint_angles = np.concatenate([self.base_joints, self.base_gripper])
        else:
            joint_angles = np.concatenate([self.base_joints, self.base_gripper])
        
        self.ring_buffer.put({
            'joint_angles': joint_angles.astype(self.dtype),
            'receive_timestamp': np.float32(time.time())
        })
        self.ready_event.set()

        # 主数据采集循环：仅读取GELLO数据并写入ring buffer
        iteration = 0
        print("[SmallArm] 启动数据采集循环（读取GELLO数据，通过RealEnv控制UR）...")
        
        while not self.stop_event.is_set():
            current_time = time.time()

            # 检查是否有关节电流反馈（从RealEnv传来）
            if self.current_feedback_queue is not None:
                try:
                    # 非阻塞获取电流数据
                    while not self.current_feedback_queue.empty():
                        current_data = self.current_feedback_queue.get_nowait()
                        self.latest_joint_currents = current_data['joint_currents']
                        self.latest_current_timestamp = current_data['timestamp']
                except:
                    pass

            # 获取关节角度
            if self.use_gello:
                try:
                    ur_joints, gripper_val = self._get_gello_joint_angles()
                    joint_angles = np.concatenate([ur_joints, [gripper_val]]).astype(self.dtype)
                    
                    # # 打印GELLO读取的数据（每50次迭代打印一次）
                    # if iteration % 50 == 0:
                    #     joints_deg = np.degrees(ur_joints)
                    #     print(f"\n[SmallArm-GELLO] 读取到的关节角度(度): {joints_deg}")
                    #     print(f"[SmallArm-GELLO] 夹爪值: {gripper_val:.3f}")
                        
                    #     # 如果有电流反馈，也打印出来
                    #     if self.latest_joint_currents is not None:
                    #         print(f"[SmallArm-电流] 关节电流(A): {self.latest_joint_currents}")
                    #         if self.latest_current_timestamp is not None:
                    #             latency = time.time() - self.latest_current_timestamp
                    #             print(f"[SmallArm-电流] 电流反馈延迟: {latency*1000:.1f}ms")

                except Exception as e:
                    print(f"[SmallArm] 获取 GELLO 数据失败: {e}")
                    joint_angles = np.zeros(7, dtype=self.dtype)
            else:
                # 伪数据模式：生成全0动作
                joint_angles = np.zeros(7, dtype=self.dtype)

            # 放入ring buffer供主进程读取
            self.ring_buffer.put({
                'joint_angles': joint_angles,
                'receive_timestamp': np.float32(current_time)
            })

            iteration += 1
            
            # 按照指定频率休眠
            time.sleep(1/self.frequency)
