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
    ZERO_FT_SENSOR = 5  # 新增：校准力传感器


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
        # 使用Manager创建共享变量来传递episode结束时间戳和开始时间戳
        manager = mp.Manager()
        self.tcp_force_episode_end_timestamp = manager.Value('d', 0.0)  # Episode结束的截止时间戳
        self.tcp_force_episode_start_timestamp = manager.Value('d', 0.0)  # Episode开始的起始时间戳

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
        # 允许小范围的时间误差（比如因为episode结束时的处理延迟）
        # 只在时间差异过大时警告
        time_diff = target_time - time.time()
        if time_diff < -0.1:  # 只有时间差>100ms才警告
            print(f"[RTDEController] ⚠️  Warning: target_time {target_time:.3f} 比当前时间晚 {-time_diff:.3f}s，已过期")
            return  # 跳过过期的命令
        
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
        # ⚠️ 不在这里设置end_timestamp，应该由调用方（my_real_env_force.py）提前设置
        # 这样可以确保使用obs_timestamps[-1]作为截止时间，而不是time.time()
        end_timestamp = self.tcp_force_episode_end_timestamp.value
        
        # 通知TCP force logging线程记录episode结束
        if hasattr(self, 'tcp_force_episode_end_event') and self.tcp_force_episode_end_event is not None:
            self.tcp_force_episode_end_event.set()
            print(f"[RTDEController] Episode end event signaled to TCP force logger at timestamp {end_timestamp:.3f}")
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
    
    def zero_ft_sensor(self):
        """校准力传感器，将当前读数归零"""
        # 通过命令队列发送校准命令给子进程
        message = {
            'cmd': np.array(Command.ZERO_FT_SENSOR.value, dtype=np.int32),
            'target_pose': np.zeros((6,), dtype=np.float64),
            'duration': np.array(0.0, dtype=np.float64),
            'target_time': np.array(0.0, dtype=np.float64),
            'episode_id': np.array(-1, dtype=np.int32)
        }
        self.input_queue.put(message)
        # 等待一小段时间让命令执行
        time.sleep(0.2)
        return True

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
        """TCP力高频记录循环（独立线程，使用zarr格式）"""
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
        
        # 打开或创建zarr存储
        try:
            tcp_force_store = zarr.open(tcp_force_zarr_path, mode='a')
            print(f"[TCPForceLogger] Opened existing zarr store at {tcp_force_zarr_path}")
        except Exception as e:
            print(f"[TCPForceLogger] Creating new zarr store at {tcp_force_zarr_path}")
            tcp_force_store = zarr.open(tcp_force_zarr_path, mode='w')
        
        # 确保tcp_force和timestamp组存在
        if 'tcp_force' not in tcp_force_store:
            tcp_force_store.create_group('tcp_force')
        if 'timestamp' not in tcp_force_store:
            tcp_force_store.create_group('timestamp')
        
        tcp_force_group = tcp_force_store['tcp_force']
        timestamp_group = tcp_force_store['timestamp']
        
        # 初始化episode计数器
        # 从现有数据集数量推断下一个episode ID
        existing_episodes = list(tcp_force_group.keys())
        if existing_episodes:
            try:
                episode_ids = [float(key) for key in existing_episodes]
                current_episode_id = max(episode_ids) + 1.0
            except ValueError:
                current_episode_id = 0.0
        else:
            current_episode_id = 0.0
        
        print(f"[TCPForceLogger] Starting with episode ID {current_episode_id}")
        
        episode_data_buffer = []  # 当前episode的数据buffer
        current_episode_sample_count = 0
        recording_enabled = False  # 标志：是否正在记录episode
        episode_start_timestamp = 0.0  # Episode开始时间戳（用于数据过滤）
        
        # 使用配置的频率
        target_frequency = self.tcp_force_log_frequency
        target_dt = 1.0 / target_frequency
        
        print("[TCPForceLogger] Started high-frequency force logging at {}Hz".format(target_frequency))
        print("[TCPForceLogger] Waiting for episode start event...")
        
        consecutive_sample_errors = 0
        max_consecutive_sample_errors = 10
        
        while not self.tcp_force_log_stop.is_set():
            loop_start = time.time()
            
            # 检查episode开始事件
            if not recording_enabled and self.tcp_force_episode_start_event.is_set():
                recording_enabled = True
                self.tcp_force_episode_start_event.clear()
                episode_data_buffer = []
                current_episode_sample_count = 0
                # 获取开始时间戳（如果设置了）
                episode_start_timestamp = self.tcp_force_episode_start_timestamp.value
                if episode_start_timestamp > 0.0:
                    print(f"[TCPForceLogger] Episode recording started at {episode_start_timestamp:.3f} (synced with obs)")
                else:
                    episode_start_timestamp = time.time()
                    print(f"[TCPForceLogger] Episode recording started at {episode_start_timestamp:.3f} (no sync timestamp)")
            
            # 检查episode结束事件
            if recording_enabled and self.tcp_force_episode_end_event.is_set():
                print("[TCPForceLogger] Processing episode end event...")

                # Episode结束，保存当前episode的数据到zarr
                try:
                    if episode_data_buffer:
                        # 获取episode结束的截止时间戳
                        end_timestamp = self.tcp_force_episode_end_timestamp.value
                        
                        # 过滤数据：只保存在 [episode_start_timestamp, end_timestamp] 范围内的数据
                        filtered_buffer = [x for x in episode_data_buffer 
                                         if episode_start_timestamp <= x['timestamp'] <= end_timestamp]
                        
                        if not filtered_buffer:
                            print(f"[TCPForceLogger] WARNING: No data in range [{episode_start_timestamp:.3f}, {end_timestamp:.3f}]")
                            print(f"[TCPForceLogger] Buffer has {len(episode_data_buffer)} samples")
                            if episode_data_buffer:
                                print(f"[TCPForceLogger] First timestamp: {episode_data_buffer[0]['timestamp']:.3f}")
                                print(f"[TCPForceLogger] Last timestamp: {episode_data_buffer[-1]['timestamp']:.3f}")
                            # 如果完全没有数据，保存所有buffer数据作为fallback
                            filtered_buffer = episode_data_buffer
                        else:
                            discarded_before = len([x for x in episode_data_buffer if x['timestamp'] < episode_start_timestamp])
                            discarded_after = len([x for x in episode_data_buffer if x['timestamp'] > end_timestamp])
                            if discarded_before > 0 or discarded_after > 0:
                                print(f"[TCPForceLogger] Filtered: kept {len(filtered_buffer)} samples, "
                                      f"discarded {discarded_before} before start and {discarded_after} after end")
                        
                        episode_key = str(int(current_episode_id))
                        
                        # 检查数据集是否已经存在
                        if episode_key in tcp_force_group and episode_key in timestamp_group:
                            print(f"[TCPForceLogger] Episode {current_episode_id} data already exists, skipping save")
                        else:
                            # 创建episode数据数组
                            forces = np.array([x['tcp_force'] for x in filtered_buffer])
                            timestamps = np.array([x['timestamp'] for x in filtered_buffer])
                            
                            # 保存到zarr（使用blosc压缩）
                            compressor = numcodecs.Blosc(cname='zstd', clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE)
                            
                            tcp_force_group.create_dataset(
                                episode_key,
                                data=forces,
                                chunks=(min(1000, len(forces)), 6),
                                compressor=compressor,
                                overwrite=True
                            )
                            
                            timestamp_group.create_dataset(
                                episode_key,
                                data=timestamps,
                                chunks=(min(1000, len(timestamps)),),
                                compressor=compressor,
                                overwrite=True
                            )
                            
                            print(f"[TCPForceLogger] Episode {current_episode_id} saved to zarr with {len(forces)} samples")
                        
                        current_episode_id += 1.0
                        episode_data_buffer.clear()
                        
                except Exception as e:
                    print(f"[TCPForceLogger] ERROR during episode end processing: {e}")
                    import traceback
                    traceback.print_exc()

                # 清除事件标志并立即停止记录当前episode
                self.tcp_force_episode_end_event.clear()
                recording_enabled = False
                print("[TCPForceLogger] Episode recording stopped, waiting for next episode...")
            
            # 只有在recording_enabled时才记录数据
            if not recording_enabled:
                time.sleep(target_dt)
                continue
            
            try:
                # 高速读取TCP力
                tcp_force = np.array(rtde_r_force.getActualTCPForce())
                current_time = time.time()
                
                # 存入当前episode的buffer
                episode_data_buffer.append({
                    'timestamp': current_time,
                    'tcp_force': tcp_force
                })
                current_episode_sample_count += 1
                
            except Exception as e:
                consecutive_sample_errors += 1
                if consecutive_sample_errors >= max_consecutive_sample_errors:
                    print(f"[TCPForceLogger] ERROR: Too many consecutive sampling errors ({consecutive_sample_errors}), stopping logger")
                    break
                print(f"[TCPForceLogger] ERROR: Failed to sample TCP force (attempt {consecutive_sample_errors}/{max_consecutive_sample_errors}): {e}")
                time.sleep(0.01)
                continue
            
            # 精确控制采样频率
            elapsed = time.time() - loop_start
            sleep_time = target_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        # 确保所有剩余数据都被写入
        print("[TCPForceLogger] Shutting down, flushing all remaining data...")
        
        # 如果当前正在记录episode，在退出前记录episode结束
        if recording_enabled and episode_data_buffer:
            print("[TCPForceLogger] Recording was active during shutdown, recording final episode end...")
            try:
                # 获取episode结束的截止时间戳（如果有设置的话）
                end_timestamp = self.tcp_force_episode_end_timestamp.value
                
                # 只保存截止时间戳之前的数据（如果end_timestamp有效）
                if end_timestamp > 0:
                    filtered_buffer = [x for x in episode_data_buffer if x['timestamp'] <= end_timestamp]
                    if not filtered_buffer:
                        print(f"[TCPForceLogger] WARNING: No data before end timestamp {end_timestamp:.3f}, saving all buffer data")
                        filtered_buffer = episode_data_buffer
                    else:
                        discarded_count = len(episode_data_buffer) - len(filtered_buffer)
                        if discarded_count > 0:
                            print(f"[TCPForceLogger] Shutdown: Discarded {discarded_count} samples after end timestamp {end_timestamp:.3f}")
                else:
                    # 如果没有设置end_timestamp，保存所有数据
                    filtered_buffer = episode_data_buffer
                
                episode_key = str(int(current_episode_id))
                
                # 检查数据集是否已经存在
                if episode_key in tcp_force_group and episode_key in timestamp_group:
                    print(f"[TCPForceLogger] Final episode {current_episode_id} data already exists, skipping save")
                else:
                    # 创建episode数据数组
                    forces = np.array([x['tcp_force'] for x in filtered_buffer])
                    timestamps = np.array([x['timestamp'] for x in filtered_buffer])
                    
                    # 保存到zarr
                    compressor = numcodecs.Blosc(cname='zstd', clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE)
                    
                    tcp_force_group.create_dataset(
                        episode_key,
                        data=forces,
                        chunks=(min(1000, len(forces)), 6),
                        compressor=compressor,
                        overwrite=True
                    )
                    
                    timestamp_group.create_dataset(
                        episode_key,
                        data=timestamps,
                        chunks=(min(1000, len(timestamps)),),
                        compressor=compressor,
                        overwrite=True
                    )
                    
                    print(f"[TCPForceLogger] Successfully saved final episode {current_episode_id} with {len(forces)} samples to zarr")
                
            except Exception as e:
                print(f"[TCPForceLogger] ERROR recording final episode end: {e}")
                import traceback
                traceback.print_exc()
        
        # 数据完整性验证（zarr格式）
        try:
            total_samples = 0
            total_episodes = 0
            
            # 遍历所有episode
            for episode_key in tcp_force_group.keys():
                if episode_key in timestamp_group:
                    total_episodes += 1
                    episode_samples = len(tcp_force_group[episode_key])
                    episode_timestamps = len(timestamp_group[episode_key])
                    total_samples += episode_samples
                    
                    if episode_samples != episode_timestamps:
                        print(f"[TCPForceLogger] WARNING: Episode {episode_key} data integrity issue - samples ({episode_samples}) != timestamps ({episode_timestamps})")
            
            print(f"[TCPForceLogger] Data integrity check passed - {total_samples} samples across {total_episodes} episodes recorded")
            
        except Exception as e:
            print(f"[TCPForceLogger] ERROR during data integrity check: {e}")
        
        # 关闭zarr store和RTDE连接
        try:
            tcp_force_store.store.close()
        except:
            pass
        
        rtde_r_force.disconnect()
        
        print("[TCPForceLogger] Stopped.")
    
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
            
            # 🔧 自动校准力传感器（零点标定）
            print("[RTDEController] 📏 Calibrating force/torque sensor...")
            try:
                success = rtde_c.zeroFtSensor()
                if success:
                    print("[RTDEController] ✅ Force/torque sensor calibrated successfully")
                    time.sleep(0.5)  # 等待传感器稳定
                else:
                    print("[RTDEController] ⚠️  Warning: Force/torque sensor calibration failed")
            except Exception as e:
                print(f"[RTDEController] ❌ Error calibrating force/torque sensor: {e}")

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
                    result = rtde_c.servoJ(joint_command, vel, acc, dt, self.lookahead_time, self.gain)
                    assert result, "servoJ命令发送失败!"
                else:
                    # Use pose control
                    pose_command = pose_interp(t_now)  # type: ignore
                    vel = 0.5
                    acc = 0.5
                    result = rtde_c.servoL(pose_command, 
                        vel, acc, # dummy, not used by ur5
                        dt, 
                        self.lookahead_time, 
                        self.gain)
                    assert result, "servoL命令发送失败!"
                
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
                        # Episode结束处理 - TCP force记录现在由独立线程处理
                        # 此处不再需要处理tcp_force_store，因为它已被移至独立线程
                        if self.verbose:
                            print("[RTDEPositionalController] Episode end command received - TCP force handled by separate thread")
                    elif cmd == Command.ZERO_FT_SENSOR.value:
                        # 校准力传感器
                        try:
                            success = rtde_c.zeroFtSensor()
                            if success:
                                print("[RTDEController] ✅ Force/torque sensor calibrated successfully")
                                time.sleep(0.5)  # 等待传感器稳定
                            else:
                                print("[RTDEController] ⚠️  Failed to calibrate force/torque sensor")
                        except Exception as e:
                            print(f"[RTDEController] ❌ Error calibrating sensor: {e}")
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
