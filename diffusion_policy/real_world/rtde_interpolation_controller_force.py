import os
import time
import enum
import json
import threading
from pathlib import Path
import multiprocessing as mp
from multiprocessing.managers import SharedMemoryManager
import scipy.interpolate as si
import scipy.spatial.transform as st
import numpy as np
import zarr
import numcodecs
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface
from diffusion_policy.shared_memory.shared_memory_queue import (
    SharedMemoryQueue, Empty)
from diffusion_policy.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer
from diffusion_policy.common.pose_trajectory_interpolator import PoseTrajectoryInterpolator
from diffusion_policy.common.joint_trajectory_interpolator import JointTrajectoryInterpolator

class Command(enum.Enum):
    STOP = 0
    SERVOL = 1
    SCHEDULE_WAYPOINT = 2
    SERVOJ = 3
    END_EPISODE = 4  # 新增：标记Episode结束


class RTDEInterpolationController(mp.Process):
    """
    To ensure sending command to the robot with predictable latency
    this controller need its separate process (due to python GIL)
    """


    def __init__(self,
            shm_manager: SharedMemoryManager, 
            robot_ip, 
            frequency=125, 
            lookahead_time=0.1, 
            gain=300,
            max_pos_speed=0.25, # 5% of max speed
            max_rot_speed=0.16, # 5% of max speed
            launch_timeout=3,
            tcp_offset_pose=None,
            payload_mass=None,
            payload_cog=None,
            joints_init=None,
            joints_init_speed=1.05,
            soft_real_time=False,
            verbose=False,
            receive_keys=None,
            get_max_k=128,
            tcp_force_log_dir=None,  # 新增：TCP力日志目录
            tcp_force_log_frequency=120,  # 新增：TCP力记录频率
            current_feedback_queue=None,  # 新增：关节电流反馈队列
            ):
        """
        frequency: CB2=125, UR3e=500
        lookahead_time: [0.03, 0.2]s smoothens the trajectory with this lookahead time
        gain: [100, 2000] proportional gain for following target position
        max_pos_speed: m/s
        max_rot_speed: rad/s
        tcp_offset_pose: 6d pose
        payload_mass: float
        payload_cog: 3d position, center of gravity
        soft_real_time: enables round-robin scheduling and real-time priority
            requires running scripts/rtprio_setup.sh before hand.

        """
        # verify
        assert 0 < frequency <= 500
        assert 0.03 <= lookahead_time <= 0.2
        assert 100 <= gain <= 2000
        assert 0 < max_pos_speed
        assert 0 < max_rot_speed
        if tcp_offset_pose is not None:
            tcp_offset_pose = np.array(tcp_offset_pose)
            assert tcp_offset_pose.shape == (6,)
        if payload_mass is not None:
            assert 0 <= payload_mass <= 5
        if payload_cog is not None:
            payload_cog = np.array(payload_cog)
            assert payload_cog.shape == (3,)
            assert payload_mass is not None
        if joints_init is not None:
            joints_init = np.array(joints_init)
            assert joints_init.shape == (6,)

        super().__init__(name="RTDEPositionalController")
        self.robot_ip = robot_ip
        self.frequency = frequency
        self.lookahead_time = lookahead_time
        self.gain = gain
        self.max_pos_speed = max_pos_speed
        self.max_rot_speed = max_rot_speed
        self.launch_timeout = launch_timeout
        self.tcp_offset_pose = tcp_offset_pose
        self.payload_mass = payload_mass
        self.payload_cog = payload_cog
        self.joints_init = joints_init
        self.joints_init_speed = joints_init_speed
        self.soft_real_time = soft_real_time
        self.verbose = verbose
        self.tcp_force_log_dir = tcp_force_log_dir
        self.tcp_force_log_frequency = tcp_force_log_frequency
        self.current_feedback_queue = current_feedback_queue
        self.current_episode_id = None  # 当前Episode ID
        # 使用multiprocessing.Event以支持跨进程通信
        self.tcp_force_episode_end_event = mp.Event()  # Episode结束事件（用于通知TCP force线程）
        self.tcp_force_episode_start_event = mp.Event()  # Episode开始事件（用于通知TCP force线程）
        
        # 确保事件初始状态为未设置
        self.tcp_force_episode_end_event.clear()
        self.tcp_force_episode_start_event.clear()

        # build input queue
        example = {
            'cmd': Command.SERVOL.value,
            'target_pose': np.zeros((6,), dtype=np.float64),
            'target_joints': np.zeros((6,), dtype=np.float64),  # 添加关节空间控制
            'duration': 0.0,
            'target_time': 0.0,
            'episode_id': -1  # 添加episode_id字段
        }
        input_queue = SharedMemoryQueue.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            buffer_size=256
        )

        # build ring buffer
        if receive_keys is None:
            receive_keys = [
                'ActualTCPPose',
                'ActualTCPSpeed',
                'ActualQ',
                'ActualQd',
                'ActualCurrent',  # 关节电流
                'ActualTCPForce',  # 六维末端力

                'TargetTCPPose',
                'TargetTCPSpeed',
                'TargetQ',
                'TargetQd'
            ]
        rtde_r = RTDEReceiveInterface(hostname=robot_ip)
        example = dict()
        for key in receive_keys:
            example[key] = np.array(getattr(rtde_r, 'get'+key)())
        example['robot_receive_timestamp'] = time.time()
        ring_buffer = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            get_max_k=get_max_k,
            get_time_budget=0.2,
            put_desired_frequency=frequency
        )

        self.ready_event = mp.Event()
        self.input_queue = input_queue
        self.ring_buffer = ring_buffer
        self.receive_keys = receive_keys
    
    # ========= launch method ===========
    def start(self, wait=True):
        super().start()
        if wait:
            self.start_wait()
        if self.verbose:
            print("[RTDEPositionalController] Controller process spawned at {}".format(self.pid))

    def stop(self, wait=True):
        message = {
            'cmd': np.array(Command.STOP.value, dtype=np.int32),
            'target_pose': np.zeros((6,), dtype=np.float64),
            'duration': np.array(0.0, dtype=np.float64),
            'target_time': np.array(0.0, dtype=np.float64),
            'episode_id': np.array(-1, dtype=np.int32)
        }
        self.input_queue.put(message)
        if wait:
            self.stop_wait()

    def start_wait(self):
        self.ready_event.wait(self.launch_timeout)
        assert self.is_alive()
    
    def stop_wait(self):
        self.join()
    
    @property
    def is_ready(self):
        return self.ready_event.is_set()

    # ========= context manager ===========
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        
    # ========= command methods ============
    def servoL(self, pose, duration=0.1):
        """
        duration: desired time to reach pose
        """
        assert self.is_alive()
        assert(duration >= (1/self.frequency))
        pose = np.array(pose)
        assert pose.shape == (6,)

        message = {
            'cmd': Command.SERVOL.value,
            'target_pose': pose,
            'duration': duration
        }
        self.input_queue.put(message)
    
    def schedule_waypoint(self, pose, target_time, episode_id=None):
        assert target_time > time.time()
        pose = np.array(pose)
        assert pose.shape == (6,)

        message = {
            'cmd': Command.SCHEDULE_WAYPOINT.value,
            'target_pose': pose,
            'target_time': target_time,
            'episode_id': episode_id if episode_id is not None else -1
        }
        self.input_queue.put(message)

    def schedule_joint_waypoint(self, joints, target_time, episode_id=None):
        assert target_time > time.time()
        joints = np.array(joints)
        assert joints.shape == (6,)

        message = {
            'cmd': Command.SERVOJ.value,
            'target_joints': joints,
            'target_time': target_time,
            'episode_id': episode_id if episode_id is not None else -1
        }
        self.input_queue.put(message)
    
    def end_episode(self):
        """标记当前Episode结束，更新episode_ends"""
        # 确保开始事件被清除，避免意外触发
        if hasattr(self, 'tcp_force_episode_start_event') and self.tcp_force_episode_start_event is not None:
            self.tcp_force_episode_start_event.clear()
        
        # 通知TCP force logging线程记录episode结束
        if hasattr(self, 'tcp_force_episode_end_event') and self.tcp_force_episode_end_event is not None:
            self.tcp_force_episode_end_event.set()
            print("[RTDEController] Episode end event signaled to TCP force logger")
        else:
            print("[RTDEController] WARNING: tcp_force_episode_end_event not available")
        
        # 发送END_EPISODE命令到主控制循环
        message = {
            'cmd': np.array(Command.END_EPISODE.value, dtype=np.int32),
            'target_pose': np.zeros((6,), dtype=np.float64),
            'duration': np.array(0.0, dtype=np.float64),
            'target_time': np.array(0.0, dtype=np.float64),
            'episode_id': np.array(-1, dtype=np.int32)
        }
        self.input_queue.put(message) 

    # ========= receive APIs =============
    def get_state(self, k=None, out=None):
        if k is None:
            return self.ring_buffer.get(out=out)
        else:
            return self.ring_buffer.get_last_k(k=k,out=out)
    
    def get_all_state(self):
        return self.ring_buffer.get_all()
    
    def _start_tcp_force_logging(self, log_file_path):
        """启动TCP力高频记录线程"""
        self.tcp_force_log_stop = threading.Event()
        # tcp_force_episode_end_event 已在 __init__ 中创建为 mp.Event()
        self.tcp_force_log_file = log_file_path
        self.tcp_force_log_thread = threading.Thread(
            target=self._tcp_force_logging_loop,
            daemon=True,
            name="TCPForceLogger"
        )
        self.tcp_force_log_thread.start()
        print("[RTDEController] TCP force logging thread started")
    
    def _stop_tcp_force_logging(self):
        """停止TCP力高频记录"""
        if hasattr(self, 'tcp_force_log_stop'):
            self.tcp_force_log_stop.set()
            if hasattr(self, 'tcp_force_log_thread'):
                self.tcp_force_log_thread.join(timeout=1.0)
    
    def _tcp_force_logging_loop(self):
        """TCP力高频记录循环（独立线程，120Hz采样）"""
        import zarr
        import numcodecs
        
        # 创建独立的RTDE接收连接用于高频采样
        try:
            rtde_r_force = RTDEReceiveInterface(hostname=self.robot_ip)
        except Exception as e:
            print("Failed to create separate RTDE connection for force logging: {}".format(e))
            return
        
        # 初始化Zarr存储
        tcp_force_zarr_path = str(Path(self.tcp_force_log_dir).joinpath('tcp_force_data.zarr'))
        tcp_force_store = zarr.open(tcp_force_zarr_path, mode='w')
        
        # 创建datasets
        tcp_force_store.create_dataset(
            'tcp_force',
            shape=(0, 6),
            chunks=(1000, 6),
            dtype=np.float64,
            compressor=numcodecs.Blosc(cname='zstd', clevel=5)
        )
        tcp_force_store.create_dataset(
            'timestamp',
            shape=(0,),
            chunks=(1000,),
            dtype=np.float64,
            compressor=numcodecs.Blosc(cname='zstd', clevel=5)
        )
        
        tcp_force_data_buffer = []
        tcp_force_episode_ends = []
        current_episode_sample_count = 0
        recording_enabled = False  # 标志：是否正在记录episode
        
        # 使用配置的频率（而不是硬编码）
        target_frequency = self.tcp_force_log_frequency
        target_dt = 1.0 / target_frequency
        last_sample_time = time.time()
        
        print("[TCPForceLogger] Started high-frequency force logging at {}Hz".format(target_frequency))
        print("[TCPForceLogger] Waiting for episode start event...")
        
        # 确保事件状态干净
        self.tcp_force_episode_start_event.clear()
        self.tcp_force_episode_end_event.clear()
        
        episode_start_count = 0
        episode_end_count = 0
        
        while not self.tcp_force_log_stop.is_set():
            loop_start = time.time()
            
            # 检查episode开始事件
            if not recording_enabled and self.tcp_force_episode_start_event.is_set():
                recording_enabled = True
                episode_start_count += 1
                self.tcp_force_episode_start_event.clear()  # 清除事件，避免重复触发
                print("[TCPForceLogger] Episode {} recording started at {:.3f}".format(episode_start_count, time.time()))
            
            # 检查episode结束事件
            if self.tcp_force_episode_end_event.is_set():
                if recording_enabled:
                    # Episode结束，先写入buffer数据
                    if tcp_force_data_buffer:
                        forces = np.array([x['tcp_force'] for x in tcp_force_data_buffer])
                        timestamps = np.array([x['timestamp'] for x in tcp_force_data_buffer])
                        
                        old_len = len(tcp_force_store['tcp_force'])
                        new_len = old_len + len(forces)
                        tcp_force_store['tcp_force'].resize((new_len, 6))
                        tcp_force_store['timestamp'].resize((new_len,))
                        tcp_force_store['tcp_force'][old_len:new_len] = forces
                        tcp_force_store['timestamp'][old_len:new_len] = timestamps
                        tcp_force_data_buffer.clear()
                    
                    # 记录episode_ends（仅当本episode有数据时）
                    current_total_samples = len(tcp_force_store['tcp_force'])
                    # 检查：如果本episode至少有1个样本，才记录episode_ends
                    last_episode_end = tcp_force_episode_ends[-1] if tcp_force_episode_ends else 0
                    if current_total_samples > last_episode_end:
                        tcp_force_episode_ends.append(current_total_samples)
                        tcp_force_store.attrs['episode_ends'] = tcp_force_episode_ends
                        current_episode_sample_count = 0  # 重置episode样本计数
                        
                        if self.verbose:
                            print("[TCPForceLogger] Episode {} ended at sample {}".format(
                                len(tcp_force_episode_ends)-1, current_total_samples))
                    else:
                        if self.verbose:
                            print("[TCPForceLogger] WARNING: Ignoring episode end event - no samples recorded")
                    
                    # 清除事件标志，停止当前episode记录
                    self.tcp_force_episode_end_event.clear()
                    # 确保开始事件也被清除，避免意外触发
                    self.tcp_force_episode_start_event.clear()
                    recording_enabled = False
                    episode_end_count += 1
                    print("[TCPForceLogger] Episode {} recording stopped at {:.3f}, total samples: {}".format(
                        episode_end_count, time.time(), len(tcp_force_store['tcp_force'])))
                else:
                    # 如果不在记录状态，但结束事件被设置，清除事件
                    self.tcp_force_episode_end_event.clear()
                    print("[TCPForceLogger] WARNING: Episode end event received but not recording at {:.3f}, clearing event".format(time.time()))
            
            # 只有在recording_enabled时才记录数据
            if not recording_enabled:
                # 不记录数据，但保持循环运行
                time.sleep(target_dt)
                continue
            
            try:
                # 高速读取TCP力
                tcp_force = np.array(rtde_r_force.getActualTCPForce())
                current_time = time.time()
                
                # 存入buffer
                tcp_force_data_buffer.append({
                    'timestamp': current_time,
                    'tcp_force': tcp_force
                })
                current_episode_sample_count += 1
                
                # 每100个样本批量写入（约0.83秒 @ 120Hz）
                if len(tcp_force_data_buffer) >= 100:
                    forces = np.array([x['tcp_force'] for x in tcp_force_data_buffer])
                    timestamps = np.array([x['timestamp'] for x in tcp_force_data_buffer])
                    
                    old_len = len(tcp_force_store['tcp_force'])
                    new_len = old_len + len(forces)
                    tcp_force_store['tcp_force'].resize((new_len, 6))
                    tcp_force_store['timestamp'].resize((new_len,))
                    tcp_force_store['tcp_force'][old_len:new_len] = forces
                    tcp_force_store['timestamp'][old_len:new_len] = timestamps
                    
                    tcp_force_data_buffer.clear()
                
            except Exception as e:
                print("[TCPForceLogger] Error: {}".format(e))
                time.sleep(0.01)
                continue
            
            # 精确控制采样频率
            elapsed = time.time() - loop_start
            sleep_time = target_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        # 写入剩余buffer
        if tcp_force_data_buffer:
            forces = np.array([x['tcp_force'] for x in tcp_force_data_buffer])
            timestamps = np.array([x['timestamp'] for x in tcp_force_data_buffer])
            
            old_len = len(tcp_force_store['tcp_force'])
            new_len = old_len + len(forces)
            tcp_force_store['tcp_force'].resize((new_len, 6))
            tcp_force_store['timestamp'].resize((new_len,))
            tcp_force_store['tcp_force'][old_len:new_len] = forces
            tcp_force_store['timestamp'][old_len:new_len] = timestamps
        
        # 保存episode_ends到attributes
        tcp_force_store.attrs['episode_ends'] = tcp_force_episode_ends
        
        # 关闭连接
        rtde_r_force.disconnect()
        print("[TCPForceLogger] Stopped. Total samples: {}".format(len(tcp_force_store['tcp_force'])))
    
    # ========= main loop in process ============
    def run(self):
        # enable soft real-time
        if self.soft_real_time:
            os.sched_setscheduler(
                0, os.SCHED_RR, os.sched_param(20))

        # start rtde
        robot_ip = self.robot_ip
        rtde_c = RTDEControlInterface(hostname=robot_ip)
        rtde_r = RTDEReceiveInterface(hostname=robot_ip)
        
        # 启动独立的高频TCP力采集线程
        if self.tcp_force_log_dir is not None:
            log_dir = Path(self.tcp_force_log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            self._start_tcp_force_logging(str(log_dir))
        
        # 主循环不再处理TCP力记录（由独立线程处理）
        # 保留这些变量只是为了兼容后续代码中可能的引用
        tcp_force_store = None
        tcp_force_data_buffer = []
        tcp_force_episode_ends = []

        try:
            if self.verbose:
                print("[RTDEPositionalController] Connect to robot: {}".format(robot_ip))

            # set parameters
            if self.tcp_offset_pose is not None:
                rtde_c.setTcp(self.tcp_offset_pose)
            if self.payload_mass is not None:
                if self.payload_cog is not None:
                    assert rtde_c.setPayload(self.payload_mass, self.payload_cog)
                else:
                    assert rtde_c.setPayload(self.payload_mass)
            
            # init pose
            if self.joints_init is not None:
                assert rtde_c.moveJ(self.joints_init, self.joints_init_speed, 1.4)

            # main loop
            dt = 1. / self.frequency
            curr_pose = rtde_r.getActualTCPPose()
            curr_joints = np.array(rtde_r.getActualQ())
            # use monotonic time to make sure the control loop never go backward
            curr_t = time.monotonic()
            last_waypoint_time = curr_t
            last_joint_waypoint_time = curr_t
            pose_interp = PoseTrajectoryInterpolator(
                times=[curr_t],  # type: ignore
                poses=[curr_pose]  # type: ignore
            )
            joint_interp = JointTrajectoryInterpolator(
                times=[curr_t],  # type: ignore
                joint_positions=[curr_joints]  # type: ignore
            )
            use_joint_control = False  # Flag to switch between pose and joint control
            
            iter_idx = 0
            keep_running = True
            while keep_running:
                # start control iteration
                t_start = rtde_c.initPeriod()

                # send command to robot
                t_now = time.monotonic()
                
                if use_joint_control:
                    # Use joint control
                    joint_command = joint_interp(t_now)
                    vel = 0.5  # dummy
                    acc = 0.5  # dummy
                    # assert rtde_c.servoJ(joint_command, vel, acc, dt, self.lookahead_time, self.gain)
                else:
                    # Use pose control
                    pose_command = pose_interp(t_now)  # type: ignore
                    vel = 0.5
                    acc = 0.5
                    # assert rtde_c.servoL(pose_command, 
                    #     vel, acc, # dummy, not used by ur5
                    #     dt, 
                    #     self.lookahead_time, 
                    #     self.gain)
                
                # update robot state
                state = dict()
                # 获取所有状态数据
                for key in self.receive_keys:
                    state[key] = np.array(getattr(rtde_r, 'get'+key)())
                state['robot_receive_timestamp'] = time.time()
                
                # TCP力由独立线程高频记录，此处不再处理
                
                # 发送关节电流给small_arm（如果队列存在）
                if self.current_feedback_queue is not None and 'ActualCurrent' in state:
                    current_time = time.time()
                    try:
                        # 非阻塞发送，如果队列满则跳过
                        if not self.current_feedback_queue.full():
                            self.current_feedback_queue.put_nowait({
                                'joint_currents': state['ActualCurrent'],
                                'timestamp': current_time
                            })
                    except:
                        pass  # 队列满或其他错误，静默跳过
                
                # 将状态放入ring buffer（用于观测）
                self.ring_buffer.put(state)

                # fetch command from queue
                try:
                    commands = self.input_queue.get_all()
                    n_cmd = len(commands['cmd'])
                except Empty:
                    commands = None
                    n_cmd = 0

                # execute commands
                for i in range(n_cmd):
                    command = dict()
                    for key, value in commands.items():  # type: ignore
                        command[key] = value[i]
                    cmd = command['cmd']
                    
                    # 更新当前episode_id（如果命令中包含）
                    if 'episode_id' in command and command['episode_id'] >= 0:
                        self.current_episode_id = command['episode_id']

                    if cmd == Command.STOP.value:
                        keep_running = False
                        # stop immediately, ignore later commands
                        break
                    elif cmd == Command.SERVOL.value:
                        # since curr_pose always lag behind curr_target_pose
                        # if we start the next interpolation with curr_pose
                        # the command robot receive will have discontinouity 
                        # and cause jittery robot behavior.
                        target_pose = command['target_pose']
                        duration = float(command['duration'])
                        curr_time = t_now + dt
                        t_insert = curr_time + duration
                        pose_interp = pose_interp.drive_to_waypoint(
                            pose=target_pose,
                            time=t_insert,
                            curr_time=curr_time,
                            max_pos_speed=self.max_pos_speed,
                            max_rot_speed=self.max_rot_speed
                        )
                        last_waypoint_time = t_insert
                        # Switch to pose control mode
                        use_joint_control = False
                        if self.verbose:
                            print("[RTDEPositionalController] New pose target:{} duration:{}s".format(
                                target_pose, duration))
                    elif cmd == Command.SCHEDULE_WAYPOINT.value:
                        target_pose = command['target_pose']
                        target_time = float(command['target_time'])
                        # translate global time to monotonic time
                        target_time = time.monotonic() - time.time() + target_time
                        curr_time = t_now + dt
                        pose_interp = pose_interp.schedule_waypoint(
                            pose=target_pose,
                            time=target_time,
                            max_pos_speed=self.max_pos_speed,
                            max_rot_speed=self.max_rot_speed,
                            curr_time=curr_time,
                            last_waypoint_time=last_waypoint_time
                        )
                        last_waypoint_time = target_time
                        # Switch to pose control mode
                        use_joint_control = False
                    elif cmd == Command.SERVOJ.value:
                        target_joints = command['target_joints']
                        target_time = float(command['target_time'])
                        # translate global time to monotonic time
                        target_time = time.monotonic() - time.time() + target_time
                        # 使用time.monotonic()作为curr_time，保持时间基准一致
                        # 添加dt作为预测时间（当前循环结束时的时间）
                        curr_time = time.monotonic() + dt
                        
                        # 安全检查：如果target_time <= curr_time，强制target_time领先一个控制周期
                        if target_time <= curr_time:
                            if self.verbose:
                                print(f"[RTDEController] Warning: target_time ({target_time:.4f}) <= curr_time ({curr_time:.4f}), adjusting to curr_time + dt")
                            target_time = curr_time + dt
                        
                        # Switch to joint control mode
                        use_joint_control = True
                        
                        # Use joint trajectory interpolator
                        # Assume maximum joint speed is 180 deg/s = pi rad/s
                        max_joint_speed = np.pi  # rad/s
                        
                        joint_interp = joint_interp.schedule_waypoint(
                            joints=target_joints,
                            time=target_time,
                            max_joint_speed=max_joint_speed,
                            curr_time=curr_time,
                            last_waypoint_time=last_joint_waypoint_time
                        )
                        last_joint_waypoint_time = target_time
                        
                        if self.verbose:
                            print("[RTDEPositionalController] Scheduled joint waypoint at time {}".format(target_time))
                    elif cmd == Command.END_EPISODE.value:
                        # Episode结束，记录episode_ends
                        if tcp_force_store is not None:
                            # 先将buffer中的数据写入
                            if tcp_force_data_buffer:
                                forces = np.array([x['tcp_force'] for x in tcp_force_data_buffer])
                                timestamps = np.array([x['timestamp'] for x in tcp_force_data_buffer])
                                
                                old_len = len(tcp_force_store['tcp_force'])
                                new_len = old_len + len(forces)
                                tcp_force_store['tcp_force'].resize((new_len, 6))
                                tcp_force_store['timestamp'].resize((new_len,))
                                tcp_force_store['tcp_force'][old_len:new_len] = forces
                                tcp_force_store['timestamp'][old_len:new_len] = timestamps
                                tcp_force_data_buffer.clear()
                            
                            # 记录episode结束索引
                            current_total_samples = len(tcp_force_store['tcp_force'])
                            tcp_force_episode_ends.append(current_total_samples)
                            current_episode_sample_count = 0
                            
                            # 立即保存episode_ends到zarr
                            tcp_force_store.attrs['episode_ends'] = tcp_force_episode_ends
                            
                            if self.verbose:
                                print("[RTDEPositionalController] Episode {} ended at sample {}".format(len(tcp_force_episode_ends)-1, current_total_samples))
                    else:
                        keep_running = False
                        break

                # regulate frequency
                rtde_c.waitPeriod(t_start)

                # first loop successful, ready to receive command
                if iter_idx == 0:
                    self.ready_event.set()
                iter_idx += 1

                if self.verbose:
                    print("[RTDEPositionalController] Actual frequency {}".format(1/(time.perf_counter() - t_start)))

        finally:
            # 停止TCP力记录线程
            if hasattr(self, 'tcp_force_log_stop') and hasattr(self, 'tcp_force_log_thread'):
                self._stop_tcp_force_logging()
            
            # manditory cleanup
            # decelerate
            rtde_c.servoStop()

            # terminate
            rtde_c.stopScript()
            rtde_c.disconnect()
            rtde_r.disconnect()
            self.ready_event.set()

            if self.verbose:
                print("[RTDEPositionalController] Disconnected from robot: {}".format(robot_ip))
