from typing import Optional
import pathlib
import numpy as np
import time
import shutil
import math
import threading
from collections import deque
import scipy.spatial.transform as st
from multiprocessing.managers import SharedMemoryManager
from diffusion_policy.real_world.rtde_interpolation_controller_force_1029 import RTDEInterpolationController
from diffusion_policy.real_world.multi_realsense import MultiRealsense, SingleRealsense
from diffusion_policy.real_world.video_recorder import VideoRecorder
from diffusion_policy.common.timestamp_accumulator import (
    TimestampObsAccumulator, 
    TimestampActionAccumulator,
    align_timestamps
)
from diffusion_policy.real_world.multi_camera_visualizer import MultiCameraVisualizer
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.cv2_util import (
    get_image_transform, optimal_row_cols)

# Import AG95 gripper
from utils.pyDHgripper.pyDHgripper.AG95 import Gripper

# Import tactile sensor (may be installed via pip)
Sensor = None
try:
    from xensesdk import Sensor  # type: ignore
except ImportError:
    print("⚠ Warning: xensesdk not found, tactile sensor features will be disabled")
    Sensor = None

DEFAULT_OBS_KEY_MAP = {
    # robot
    'ActualTCPPose': 'robot_eef_pose',
    'ActualTCPSpeed': 'robot_eef_pose_vel',
    'ActualQ': 'robot_joint',
    'ActualQd': 'robot_joint_vel',
    # 'ActualCurrent': 'robot_joint_current',  # 不再存储到观测，而是传给small_arm
    'ActualTCPForce': 'robot_tcp_force',  # 六维末端力 [Fx,Fy,Fz,Mx,My,Mz] (6,)，同时120Hz记录到JSON
    # timestamps
    'step_idx': 'step_idx',
    'timestamp': 'timestamp'
}





class TactileSensorMonitor:
    """Non-blocking tactile sensor monitor with dual sensors and video recording"""
    
    def __init__(self, sensor_ids=['OG000335', 'OG000410'], video_recorder=None):
        """
        Initialize dual tactile sensors.
        Args:
            sensor_ids: List of two sensor IDs [sensor_0_id, sensor_1_id]
            video_recorder: VideoRecorder instance for recording tactile diff images
        """
        if Sensor is None:
            raise RuntimeError("xensesdk not available, cannot initialize tactile sensors")
        
        self.sensor_ids = sensor_ids
        self.sensors = []
        self.sensor_0 = None
        self.sensor_1 = None
        self.last_data = {
            'sensor_0': {'diff': None, 'res_force': None, 'timestamp': None},
            'sensor_1': {'diff': None, 'res_force': None, 'timestamp': None}
        }
        self.lock = threading.Lock()
        
        # Video recording
        self.video_recorder = video_recorder
        self.is_recording = False
        self.video_writers = {}  # {sensor_idx: writer}
        self.recording_thread = None
        self.recording_stop_event = threading.Event()
        self.recording_fps = 30  # Tactile sensor sampling rate
        
        # Initialize sensors
        try:
            self.sensor_0 = Sensor.create(sensor_ids[0])  # type: ignore
            self.sensor_1 = Sensor.create(sensor_ids[1])  # type: ignore
            print(f"✓ Tactile sensors initialized: {sensor_ids}")
        except Exception as e:
            print(f"⚠ Warning: Failed to initialize tactile sensors: {e}")
            # Set sensors to None to prevent further errors
            self.sensor_0 = None
            self.sensor_1 = None
    
    def read_sensors(self):
        """
        Read data from both sensors and return synchronized data.
        Returns:
            dict: {
                'sensor_0': {'diff': ndarray, 'res_force': ndarray [6], 'timestamp': float},
                'sensor_1': {'diff': ndarray, 'res_force': ndarray [6], 'timestamp': float}
            }
        """
        # If sensors are not available, return empty data
        if self.sensor_0 is None and self.sensor_1 is None:
            return {
                'sensor_0': {'diff': None, 'res_force': None, 'timestamp': time.time()},
                'sensor_1': {'diff': None, 'res_force': None, 'timestamp': time.time()}
            }
            
        data = {}
        timestamp = time.time()
        
        try:
            # Read sensor 0
            if self.sensor_0 is not None:
                _, res_force_0, _, _, diff_0, _ = self.sensor_0.selectSensorInfo(
                    Sensor.OutputType.Force,  # type: ignore
                    Sensor.OutputType.ForceResultant,  # type: ignore
                    Sensor.OutputType.Mesh3DInit,  # type: ignore
                    Sensor.OutputType.Rectify,  # type: ignore
                    Sensor.OutputType.Difference,  # type: ignore
                    Sensor.OutputType.Depth,  # type: ignore
                )
                data['sensor_0'] = {
                    'diff': np.array(diff_0, dtype=np.float32),
                    'res_force': np.array(res_force_0, dtype=np.float32),  # [6]
                    'timestamp': timestamp
                }
            
            # Read sensor 1
            if self.sensor_1 is not None:
                _, res_force_1, _, _, diff_1, _ = self.sensor_1.selectSensorInfo(
                    Sensor.OutputType.Force,  # type: ignore
                    Sensor.OutputType.ForceResultant,  # type: ignore
                    Sensor.OutputType.Mesh3DInit,  # type: ignore
                    Sensor.OutputType.Rectify,  # type: ignore
                    Sensor.OutputType.Difference,  # type: ignore
                    Sensor.OutputType.Depth,  # type: ignore
                )
                data['sensor_1'] = {
                    'diff': np.array(diff_1, dtype=np.float32),
                    'res_force': np.array(res_force_1, dtype=np.float32),  # [6]
                    'timestamp': timestamp
                }
            
            # Update last_data
            with self.lock:
                self.last_data.update(data)
            
            return data
        except Exception as e:
            print(f"⚠ Error reading tactile sensors: {e}")
            return self.last_data.copy()
    
    def get_data_at_time(self, target_time: float):
        """
        Get tactile data closest to target time.
        Returns:
            dict: Same format as read_sensors()
        """
        with self.lock:
            return self.last_data.copy()
    
    def start_recording(self, video_paths, start_time=None):
        """
        Start recording tactile diff images to video files.
        Args:
            video_paths: List of video file paths [sensor_0_path, sensor_1_path]
            start_time: Start timestamp for synchronization
        """
        if self.sensor_0 is None and self.sensor_1 is None:
            print("⚠ No tactile sensors available, skipping recording")
            return
        
        if self.video_recorder is None:
            print("⚠ No video recorder available for tactile sensors")
            return
        
        # Stop any existing recording
        self.stop_recording()
        
        # Initialize VideoRecorder instances for each sensor
        # Create separate VideoRecorder for each sensor (similar to MultiRealsense)
        self.video_writers = {}
        self.video_paths = video_paths
        self.start_time_recording = start_time
        
        # Create VideoRecorder instance for each sensor
        for idx, path in enumerate(video_paths):
            if idx == 0 and self.sensor_0 is not None:
                # Create VideoRecorder for sensor 0
                from diffusion_policy.real_world.video_recorder import VideoRecorder
                recorder = VideoRecorder.create_h264(
                    fps=self.recording_fps,
                    codec='h264',
                    input_pix_fmt='rgb24',  # Tactile diff images are RGB
                    crf=21,
                    thread_type='FRAME',
                    thread_count=2
                )
                recorder.start(path, start_time=start_time)
                self.video_writers[0] = recorder
            elif idx == 1 and self.sensor_1 is not None:
                # Create VideoRecorder for sensor 1
                from diffusion_policy.real_world.video_recorder import VideoRecorder
                recorder = VideoRecorder.create_h264(
                    fps=self.recording_fps,
                    codec='h264',
                    input_pix_fmt='rgb24',  # Tactile diff images are RGB
                    crf=21,
                    thread_type='FRAME',
                    thread_count=2
                )
                recorder.start(path, start_time=start_time)
                self.video_writers[1] = recorder
        
        # Start recording thread
        self.is_recording = True
        self.recording_stop_event.clear()
        self.recording_thread = threading.Thread(
            target=self._recording_loop,
            daemon=True,
            name="TactileRecording"
        )
        self.recording_thread.start()
        print(f"✓ Started tactile video recording: {len(self.video_writers)} sensors")
    
    def _recording_loop(self):
        """Background thread that continuously records tactile diff images"""
        # Recording loop using VideoRecorder (same as camera recording)
        dt = 1.0 / self.recording_fps
        
        while not self.recording_stop_event.is_set() and self.is_recording:
            try:
                start_time = time.time()
                
                # Read sensor data
                data = self.read_sensors()
                timestamp = data.get('sensor_0', {}).get('timestamp') or data.get('sensor_1', {}).get('timestamp') or time.time()
                
                # Write frames to video using VideoRecorder
                if 0 in self.video_writers and data.get('sensor_0', {}).get('diff') is not None:
                    diff_img = data['sensor_0']['diff']
                    # Ensure RGB format for VideoRecorder (input_pix_fmt='rgb24')
                    if diff_img.dtype == np.float32:
                        diff_img = diff_img.astype(np.uint8)
                    # VideoRecorder expects RGB24 format
                    if len(diff_img.shape) == 2:
                        # Grayscale to RGB
                        diff_img = np.stack([diff_img] * 3, axis=-1)
                    self.video_writers[0].write_frame(diff_img, frame_time=timestamp)
                
                if 1 in self.video_writers and data.get('sensor_1', {}).get('diff') is not None:
                    diff_img = data['sensor_1']['diff']
                    if diff_img.dtype == np.float32:
                        diff_img = diff_img.astype(np.uint8)
                    if len(diff_img.shape) == 2:
                        # Grayscale to RGB
                        diff_img = np.stack([diff_img] * 3, axis=-1)
                    self.video_writers[1].write_frame(diff_img, frame_time=timestamp)
                
                # Sleep to maintain target FPS
                elapsed = time.time() - start_time
                if elapsed < dt:
                    time.sleep(dt - elapsed)
                    
            except Exception as e:
                print(f"⚠ Error in tactile recording loop: {e}")
                import traceback
                traceback.print_exc()
                break

    
    def stop_recording(self):
        """Stop recording tactile video"""
        if self.is_recording:
            self.is_recording = False
            self.recording_stop_event.set()
            
            # Wait for recording thread to finish
            if self.recording_thread is not None and self.recording_thread.is_alive():
                self.recording_thread.join(timeout=2.0)
            
            # Stop all VideoRecorder instances
            for recorder in self.video_writers.values():
                try:
                    recorder.stop()
                except:
                    pass
            
            self.video_writers = {}
            print("✓ Stopped tactile video recording")
    
    def release(self):
        """Release sensor resources"""
        # Stop recording first
        self.stop_recording()
        
        try:
            if self.sensor_0 is not None:
                self.sensor_0.release()
            if self.sensor_1 is not None:
                self.sensor_1.release()
            print("✓ Tactile sensors released")
        except Exception as e:
            print(f"⚠ Error releasing sensors: {e}")


def ur7e_fk(joints):
    """
    Forward kinematics for UR7E using Modified DH parameters.
    joints: [q1, q2, q3, q4, q5, q6] in radians
    Returns: [x, y, z, rx, ry, rz] (position in m, rotvec/axis-angle)
    """
    q1, q2, q3, q4, q5, q6 = joints
    
    # UR7E Modified DH parameters (from UR documentation)
    # Joint i: a[i-1], d[i], alpha[i-1], theta[i]
    d = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
    a = [0, -0.425, -0.3922, 0, 0, 0]
    alpha = [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0]
    
    # Modified DH transformation: Rz(theta) * Tz(d) * Tx(a) * Rx(alpha)
    def dh_transform(theta, d, a, alpha):
        ct = np.cos(theta)
        st = np.sin(theta)
        ca = np.cos(alpha)
        sa = np.sin(alpha)
        
        return np.array([
            [ct, -st*ca, st*sa, a*ct],
            [st, ct*ca, -ct*sa, a*st],
            [0, sa, ca, d],
            [0, 0, 0, 1]
        ])
    
    # Compute transformations for each joint
    T01 = dh_transform(q1, d[0], a[0], alpha[0])
    T12 = dh_transform(q2, d[1], a[1], alpha[1])
    T23 = dh_transform(q3, d[2], a[2], alpha[2])
    T34 = dh_transform(q4, d[3], a[3], alpha[3])
    T45 = dh_transform(q5, d[4], a[4], alpha[4])
    T56 = dh_transform(q6, d[5], a[5], alpha[5])
    
    # Complete transformation
    T06 = T01 @ T12 @ T23 @ T34 @ T45 @ T56
    
    position = T06[:3, 3]
    rotation_matrix = T06[:3, :3]
    rotvec = st.Rotation.from_matrix(rotation_matrix).as_rotvec()
    
    return np.concatenate([position, rotvec])

class RealEnv:
    def __init__(self, 
            # required params
            output_dir,
            robot_ip,
            # env params
            frequency=10,
            n_obs_steps=2,
            # obs
            obs_image_resolution=(640,480),
            max_obs_buffer_size=30,
            camera_serial_numbers=None,
            obs_key_map=DEFAULT_OBS_KEY_MAP,
            obs_float32=False,
            # action
            max_pos_speed=0.25,
            max_rot_speed=0.6,
            # robot
            tcp_offset=0.13,
            init_joints=False,
            # video capture params
            video_capture_fps=30,
            video_capture_resolution=(640,480),
            # saving params
            record_raw_video=True,
            thread_per_video=2,
            video_crf=21,
            # vis params
            enable_multi_cam_vis=True,
            multi_cam_vis_resolution=(640,480),
            # shared memory
            shm_manager=None,
            # 新增参数
            tcp_force_log_dir=None,  # TCP力日志目录
            tcp_force_log_frequency=60,  # TCP力记录频率
            current_feedback_queue=None  # 关节电流反馈队列（传给small_arm）
            ):
        assert frequency <= video_capture_fps
        output_dir = pathlib.Path(output_dir)
        assert output_dir.parent.is_dir()
        video_dir = output_dir.joinpath('videos')
        video_dir.mkdir(parents=True, exist_ok=True)
        zarr_path = str(output_dir.joinpath('replay_buffer.zarr').absolute())
        replay_buffer = ReplayBuffer.create_from_path(
            zarr_path=zarr_path, mode='a')

        if shm_manager is None:
            shm_manager = SharedMemoryManager()
            shm_manager.start()
        if camera_serial_numbers is None:
            camera_serial_numbers = SingleRealsense.get_connected_devices_serial()

        color_tf = get_image_transform(
            input_res=video_capture_resolution,
            output_res=obs_image_resolution, 
            # obs output rgb
            bgr_to_rgb=True)
        color_transform = color_tf
        if obs_float32:
            color_transform = lambda x: color_tf(x).astype(np.float32) / 255

        def transform(data):
            data['color'] = color_transform(data['color'])
            return data
        
        rw, rh, col, row = optimal_row_cols(
            n_cameras=len(camera_serial_numbers),
            in_wh_ratio=obs_image_resolution[0]/obs_image_resolution[1],
            max_resolution=multi_cam_vis_resolution
        )
        vis_color_transform = get_image_transform(
            input_res=video_capture_resolution,
            output_res=(rw,rh),
            bgr_to_rgb=False
        )
        def vis_transform(data):
            data['color'] = vis_color_transform(data['color'])
            return data

        recording_transfrom = None
        recording_fps = video_capture_fps
        recording_pix_fmt = 'bgr24'
        if not record_raw_video:
            recording_transfrom = transform
            recording_fps = frequency
            recording_pix_fmt = 'rgb24'

        video_recorder = VideoRecorder.create_h264(
            fps=recording_fps, 
            codec='h264',
            input_pix_fmt=recording_pix_fmt, 
            crf=video_crf,
            thread_type='FRAME',
            thread_count=thread_per_video)
        
        # Create separate video recorder for tactile sensors (30 FPS, RGB24)
        tactile_video_recorder = VideoRecorder.create_h264(
            fps=30,  # Tactile sensor rate
            codec='h264',
            input_pix_fmt='rgb24',  # Tactile diff images are RGB
            crf=video_crf,
            thread_type='FRAME',
            thread_count=2  # 2 threads per tactile sensor
        )

        realsense = MultiRealsense(
            serial_numbers=camera_serial_numbers,
            shm_manager=shm_manager,
            resolution=video_capture_resolution,
            capture_fps=video_capture_fps,
            put_fps=video_capture_fps,
            # send every frame immediately after arrival
            # ignores put_fps
            put_downsample=False,
            record_fps=recording_fps,
            enable_color=True,
            enable_depth=False,
            enable_infrared=False,
            get_max_k=max_obs_buffer_size,
            transform=transform,
            vis_transform=vis_transform,
            recording_transform=recording_transfrom,
            video_recorder=video_recorder,
            verbose=False
            )
        
        multi_cam_vis = None
        if enable_multi_cam_vis:
            multi_cam_vis = MultiCameraVisualizer(
                realsense=realsense,
                row=row,
                col=col,
                rgb_to_bgr=False
            )

        cube_diag = np.linalg.norm([1,1,1])
        j_init = np.array([0,-90,-90,-90,90,0]) / 180 * np.pi
        if not init_joints:
            j_init = None

        robot = RTDEInterpolationController(
            shm_manager=shm_manager,
            robot_ip=robot_ip,
            frequency=125, # UR5 CB3 RTDE
            lookahead_time=0.1,
            gain=300,
            max_pos_speed=float(max_pos_speed*cube_diag),
            max_rot_speed=float(max_rot_speed*cube_diag),
            launch_timeout=3,
            tcp_offset_pose=[0,0,tcp_offset,0,0,0],
            payload_mass=None,
            payload_cog=None,
            joints_init=j_init,
            joints_init_speed=1.05,
            soft_real_time=False,
            verbose=False,
            receive_keys=None,
            get_max_k=max_obs_buffer_size,
            tcp_force_log_dir=tcp_force_log_dir,  # 传递TCP力日志目录
            tcp_force_log_frequency=tcp_force_log_frequency,  # 传递记录频率
            current_feedback_queue=current_feedback_queue  # 传递电流反馈队列
            )
        self.realsense = realsense
        self.robot = robot
        self.multi_cam_vis = multi_cam_vis
        self.video_capture_fps = video_capture_fps
        self.frequency = frequency
        self.n_obs_steps = n_obs_steps
        self.max_obs_buffer_size = max_obs_buffer_size
        self.max_pos_speed = max_pos_speed
        self.max_rot_speed = max_rot_speed
        self.obs_key_map = obs_key_map
        # Initialize AG95 gripper
        self.gripper = Gripper(port='/dev/ttyUSB1')  # Adjust port if needed
        # Gripper serial port lock for thread-safe access
        self.gripper_serial_lock = threading.Lock()
        
        # 🚀 异步夹爪命令队列：避免阻塞主控制循环
        import queue
        self.gripper_command_queue = queue.Queue(maxsize=1)  # 只保留最新命令
        self.gripper_command_thread = None
        self.gripper_command_stop = threading.Event()
        
        # Gripper history buffer for accurate timestamp alignment
        self.gripper_history = deque(maxlen=1000)  # Keep last 1000 samples
        self.gripper_lock = threading.Lock()
        self.gripper_monitor_stop = threading.Event()
        
        # Defer tactile sensor initialization to avoid conflicts with RealSense
        # Will be initialized in start() method after RealSense is ready
        self.tactile_monitor = None
        self.tactile_sensor_ids = ['OG000335', 'OG000410']  # Store for later initialization
        self.tactile_video_recorder = tactile_video_recorder  # Store for tactile video recording
        
        # Tactile sensor monitoring
        self.tactile_history = deque(maxlen=1000)  # Keep last 1000 samples
        self.tactile_lock = threading.Lock()
        self.tactile_monitor_stop = threading.Event()
        self.tactile_monitor_thread = None
        
        # 🚀 优化：缓存最近的触觉数据，避免频繁查询历史
        self.tactile_cache = {'sensor_0': None, 'sensor_1': None}
        self.tactile_cache_timestamp = 0.0
        self.tactile_cache_lock = threading.Lock()
        
        self.gripper_monitor_thread = None
        # recording
        self.output_dir = output_dir
        self.video_dir = video_dir
        self.replay_buffer = replay_buffer
        # temp memory buffers
        self.last_realsense_data = None
        # recording buffers
        self.obs_accumulator = None
        self.action_accumulator = None
        self.stage_accumulator = None

        self.start_time = None
    
    # ======== start-stop API =============
    @property
    def is_ready(self):
        return self.realsense.is_ready and self.robot.is_ready
    
    def start(self, wait=True):
        print("[RealEnv] Starting realsense...")
        self.realsense.start(wait=False)
        print("[RealEnv] Starting robot...")
        self.robot.start(wait=False)
        if self.multi_cam_vis is not None:
            print("[RealEnv] Starting multi_cam_vis...")
            self.multi_cam_vis.start(wait=False)
        
        # Wait for realsense and robot to be ready BEFORE starting tactile sensors
        # This avoids device conflicts during initialization
        if wait:
            print("[RealEnv] Waiting for realsense and robot...")
            self.realsense.start_wait()
            print("[RealEnv] Realsense ready!")
            self.robot.start_wait()
            print("[RealEnv] Robot ready!")
            if self.multi_cam_vis is not None:
                print("[RealEnv] Waiting for multi_cam_vis...")
                self.multi_cam_vis.start_wait()
                print("[RealEnv] Multi_cam_vis ready!")
            
        # Start gripper monitoring thread AFTER realsense/robot are ready
        print("[RealEnv] Starting gripper monitor...")
        self._start_gripper_monitor()
        
        # Initialize tactile sensors AFTER RealSense to avoid device conflicts
        print("[RealEnv] Initializing tactile sensors...")
        if Sensor is not None and self.tactile_monitor is None:
            try:
                self.tactile_monitor = TactileSensorMonitor(
                    sensor_ids=self.tactile_sensor_ids,
                    video_recorder=self.tactile_video_recorder  # Pass video recorder
                )
                print("✓ Tactile sensors initialized successfully")
            except Exception as e:
                print(f"⚠ Tactile sensors not available: {e}")
                self.tactile_monitor = None
        
        # Start tactile sensor monitoring thread AFTER realsense/robot are ready
        print("[RealEnv] Starting tactile monitor...")
        self._start_tactile_monitor()
        
        if wait:
            print("[RealEnv] All components ready!")

    def stop(self, wait=True):
        self.end_episode()
        # Stop gripper monitoring thread
        self._stop_gripper_monitor()
        # Stop tactile sensor monitoring thread
        self._stop_tactile_monitor()
        # Release tactile sensors
        if self.tactile_monitor is not None:
            self.tactile_monitor.release()
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.stop(wait=False)
        self.robot.stop(wait=False)
        self.realsense.stop(wait=False)
        if wait:
            self.stop_wait()

    def start_wait(self):
        # This method is now a no-op since we already waited in start()
        # Kept for backwards compatibility
        pass
    
    def stop_wait(self):
        self.robot.stop_wait()
        self.realsense.stop_wait()
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.stop_wait()
    
    # ========= gripper monitoring ===========
    def _start_gripper_monitor(self):
        """Start background thread to continuously sample gripper position"""
        if self.gripper_monitor_thread is None or not self.gripper_monitor_thread.is_alive():
            self.gripper_monitor_stop.clear()
            self.gripper_monitor_thread = threading.Thread(
                target=self._gripper_monitor_loop,
                daemon=True,
                name="GripperMonitor"
            )
            self.gripper_monitor_thread.start()
        
        # 启动异步夹爪命令线程
        if self.gripper_command_thread is None or not self.gripper_command_thread.is_alive():
            self.gripper_command_stop.clear()
            self.gripper_command_thread = threading.Thread(
                target=self._gripper_command_loop,
                daemon=True,
                name="GripperCommand"
            )
            self.gripper_command_thread.start()
    
    def _stop_gripper_monitor(self):
        """Stop gripper monitoring thread"""
        if self.gripper_monitor_thread is not None and self.gripper_monitor_thread.is_alive():
            self.gripper_monitor_stop.set()
            self.gripper_monitor_thread.join(timeout=1.0)
        
        # 停止异步夹爪命令线程
        if self.gripper_command_thread is not None and self.gripper_command_thread.is_alive():
            self.gripper_command_stop.set()
            self.gripper_command_thread.join(timeout=1.0)
    
    def _gripper_command_loop(self):
        """异步夹爪命令处理线程：从队列取命令并执行"""
        print("[GripperCommand] 🚀 Async gripper command thread started")
        
        while not self.gripper_command_stop.is_set():
            try:
                # 从队列获取命令，超时0.1秒
                try:
                    gripper_pos = self.gripper_command_queue.get(timeout=0.1)
                except:
                    continue
                
                # 执行夹爪命令（这里会阻塞80-120ms）
                t_start = time.time()
                with self.gripper_serial_lock:
                    self.gripper.set_pos(int(gripper_pos))
                t_elapsed = time.time() - t_start
                
                # 偶尔打印执行时间
                if hasattr(self, '_gripper_cmd_count'):
                    self._gripper_cmd_count += 1
                else:
                    self._gripper_cmd_count = 1
                
                if self._gripper_cmd_count % 10 == 0:
                    print(f"[GripperCommand] ✅ Executed pos={gripper_pos} in {t_elapsed*1000:.1f}ms")
                    
            except Exception as e:
                print(f"[GripperCommand] ⚠️  Error: {e}")
        
        print("[GripperCommand] 🛑 Async gripper command thread stopped")
    
    def _gripper_monitor_loop(self):
        """Background loop that continuously reads gripper position"""
        sample_count = 0
        consecutive_errors = 0
        max_consecutive_errors = 30  # 提高容错次数
        error_count = 0  # 统计错误次数
        last_error_print_time = 0  # 上次打印错误的时间
        last_valid_pos = None  # 初始化为None，在第一次有效读数后设置
        
        # 🔧 初始化阶段：清空串口缓冲区，读取几次丢弃数据
        print("[GripperMonitor] 🔄 Initializing gripper serial port...")
        for i in range(3):
            try:
                with self.gripper_serial_lock:
                    self.gripper.ser.flush()  # 清空输入输出缓冲区
                    _ = self.gripper.read_pos()  # 读取并丢弃
                time.sleep(0.15)  # 等待串口稳定
            except:
                pass
        print("[GripperMonitor] ✅ Gripper serial port initialized")
        
        # 🔧 初始化阶段：读取几个有效值来确定初始位置
        print("[GripperMonitor] 🔄 Determining initial gripper position...")
        init_readings = []
        for i in range(5):  # 读取5个初始值
            try:
                with self.gripper_serial_lock:
                    pos = self.gripper.read_pos()
                    print(f"[GripperMonitor] 🔍 INIT READ: pos={pos} (type: {type(pos)})")
                if pos is not None and -100 <= pos <= 1100:  # 基本有效性检查
                    init_readings.append(pos)
                time.sleep(0.1)
            except Exception as e:
                print(f"[GripperMonitor] ⚠️  Init read error: {e}")
        
        # 使用初始读数的中位数作为last_valid_pos
        if init_readings:
            last_valid_pos = float(np.median(init_readings))
            print(f"[GripperMonitor] ✅ Initial position determined: {last_valid_pos:.1f} (from {len(init_readings)} readings)")
        else:
            last_valid_pos = 500.0  # 回退到默认值
            print("[GripperMonitor] ⚠️  Could not determine initial position, using default: 500.0")
        
        # 🔧 滑动窗口滤波：连续3次读数的中位数，过滤瞬时噪声
        recent_readings = deque(maxlen=3)
        
        while not self.gripper_monitor_stop.is_set():
            try:
                # 🔍 这里是主要读取位置！
                with self.gripper_serial_lock:
                    pos = self.gripper.read_pos()  # 每0.1秒读取一次
                
                # 完全跳过所有过滤和错误处理，直接保存原始值
                # 如果是None，直接保存None
                # 如果是任何数值，直接保存
                
                # 直接保存到历史，不做任何处理
                timestamp = time.time()
                with self.gripper_lock:
                    self.gripper_history.append({
                        'timestamp': timestamp,
                        'position': pos  # 保存原始值，包括None
                    })
                
                # 降低打印频率：每500次（约50秒 @ 10Hz）
                sample_count += 1
                if sample_count % 500 == 0:
                    with self.gripper_lock:
                        history_size = len(self.gripper_history)
                    print(f"[GripperMonitor] ✅ Pos: {pos}, History: {history_size}, Errors: {error_count}")
                    
                # 移除连续错误检查，让它永远运行
                # if consecutive_errors >= max_consecutive_errors:
                #     print(f"[GripperMonitor] 🛑 Too many consecutive errors ({consecutive_errors}), stopping monitor")
                #     break
                    
            except Exception as e:
                # 即使出现异常也打印出来
                # 仍然保存异常信息到历史
                timestamp = time.time()
                with self.gripper_lock:
                    self.gripper_history.append({
                        'timestamp': timestamp,
                        'position': None,  # 异常时保存None
                        'error': str(e)   # 保存错误信息
                    })
                # 不要增加错误计数，不要停止监控
                # consecutive_errors += 1
                # if consecutive_errors >= max_consecutive_errors:
                #     print(f"[GripperMonitor] Too many consecutive errors, stopping monitor")
                #     break
                    
            # ⚠️ 关键：夹爪read_pos()内部有固定80ms延迟（硬件限制）
            # 理论最高频率：12.5Hz (1000ms / 80ms)
            # 实际采样频率：10Hz (100ms间隔)
            # 为什么这么慢？
            #   - Modbus RTU协议：串口通信需要等待硬件响应
            #   - 夹爪固件处理时间：约60-80ms
            #   - AG95/Gripper.py:102 行：time.sleep(0.08) 固定延迟
            # 📊 如果提高频率会怎样？
            #   - 50ms (20Hz): 串口阻塞，读取失败率增加
            #   - 20ms (50Hz): 大量None返回，consecutive_errors触发退出
            time.sleep(0.1)  # 10Hz采样频率（匹配硬件限制）
    
    def _get_gripper_position_at_time(self, target_time: float) -> float:
        """
        Get gripper position at specific timestamp using linear interpolation.
        If no history, return current reading.
        """
        with self.gripper_lock:
            if len(self.gripper_history) < 2:
                # Not enough history for interpolation, read current position with serial lock
                try:
                    with self.gripper_serial_lock:
                        pos = self.gripper.read_pos()
                    return float(pos) if pos is not None else 0.0
                except:
                    return 0.0

            # Sort history by timestamp for interpolation
            history_list = sorted(self.gripper_history, key=lambda x: x['timestamp'])

            # Find bracketing points for interpolation
            before = None
            after = None
            for item in history_list:
                if item['timestamp'] <= target_time:
                    before = item
                elif item['timestamp'] > target_time:
                    after = item
                    break

            if before and after:
                # Linear interpolation
                t1, p1 = before['timestamp'], before['position']
                t2, p2 = after['timestamp'], after['position']
                if t2 != t1:
                    interpolated_pos = p1 + (p2 - p1) * (target_time - t1) / (t2 - t1)
                    return float(interpolated_pos)
            elif before:
                return float(before['position'])
            elif after:
                return float(after['position'])

            # Fallback to closest point
            closest = min(self.gripper_history,
                         key=lambda x: abs(x['timestamp'] - target_time))
            return float(closest['position'])

    # ========= tactile sensor monitoring ===========
    def _start_tactile_monitor(self):
        """Start background thread to continuously sample tactile sensors"""
        if self.tactile_monitor is not None and (self.tactile_monitor_thread is None or not self.tactile_monitor_thread.is_alive()):
            self.tactile_monitor_stop.clear()
            self.tactile_monitor_thread = threading.Thread(
                target=self._tactile_monitor_loop,
                daemon=True,
                name="TactileMonitor"
            )
            self.tactile_monitor_thread.start()
    
    def _stop_tactile_monitor(self):
        """Stop tactile sensor monitoring thread"""
        if self.tactile_monitor_thread is not None and self.tactile_monitor_thread.is_alive():
            self.tactile_monitor_stop.set()
            self.tactile_monitor_thread.join(timeout=1.0)
    
    def _tactile_monitor_loop(self):
        """Background loop that continuously reads tactile sensor data"""
        while not self.tactile_monitor_stop.is_set():
            try:
                tactile_data = self.tactile_monitor.read_sensors()  # type: ignore
                timestamp = time.time()
                
                # Store data for both sensors
                history_entry = {'timestamp': timestamp, 'sensor_0': None, 'sensor_1': None}  # type: dict
                
                if 'sensor_0' in tactile_data:
                    s0 = tactile_data['sensor_0']
                    if s0 is not None and s0['diff'] is not None and s0['res_force'] is not None:
                        history_entry['sensor_0'] = {
                            'diff': s0['diff'].copy(),  # type: ignore
                            'res_force': s0['res_force'].copy()  # type: ignore
                        }
                
                if 'sensor_1' in tactile_data:
                    s1 = tactile_data['sensor_1']
                    if s1 is not None and s1['diff'] is not None and s1['res_force'] is not None:
                        history_entry['sensor_1'] = {
                            'diff': s1['diff'].copy(),  # type: ignore
                            'res_force': s1['res_force'].copy()  # type: ignore
                        }
                
                # Only store if we have data from at least one sensor
                if 'sensor_0' in history_entry or 'sensor_1' in history_entry:
                    with self.tactile_lock:
                        self.tactile_history.append(history_entry)
                    
                    # 🚀 更新缓存：保存最新的触觉数据，供get_obs()快速访问
                    with self.tactile_cache_lock:
                        if 'sensor_0' in history_entry and history_entry['sensor_0'] is not None:
                            self.tactile_cache['sensor_0'] = history_entry['sensor_0']  # type: ignore
                        if 'sensor_1' in history_entry and history_entry['sensor_1'] is not None:
                            self.tactile_cache['sensor_1'] = history_entry['sensor_1']  # type: ignore
                        self.tactile_cache_timestamp = timestamp
                        
            except Exception as e:
                print(f"[TactileMonitor] Error reading tactile sensors: {e}")
            
            # Sample at 30 Hz (adjust as needed)
            time.sleep(1/30)
    
    def _get_tactile_data_at_time(self, target_time: float):
        """
        Get interpolated tactile sensor data at a specific timestamp.
        Returns dict with 'sensor_0' and/or 'sensor_1' keys containing diff and force data.
        """
        if not self.tactile_history:
            return {'sensor_0': None, 'sensor_1': None}
            
        with self.tactile_lock:
            history = list(self.tactile_history)
            
        if not history:
            return {'sensor_0': None, 'sensor_1': None}
            
        # Find the closest data points
        closest_before = None
        closest_after = None
        
        for entry in history:
            if entry['timestamp'] <= target_time:
                if closest_before is None or entry['timestamp'] > closest_before['timestamp']:
                    closest_before = entry
            elif entry['timestamp'] > target_time:
                if closest_after is None or entry['timestamp'] < closest_after['timestamp']:
                    closest_after = entry
        
        # If we have exact match
        if closest_before and closest_before['timestamp'] == target_time:
            result = {'sensor_0': None, 'sensor_1': None}
            if 'sensor_0' in closest_before:
                result['sensor_0'] = closest_before['sensor_0']
            if 'sensor_1' in closest_before:
                result['sensor_1'] = closest_before['sensor_1']
            return result
            
        # If we only have data before target time
        if closest_before and not closest_after:
            result = {'sensor_0': None, 'sensor_1': None}
            if 'sensor_0' in closest_before:
                result['sensor_0'] = closest_before['sensor_0']
            if 'sensor_1' in closest_before:
                result['sensor_1'] = closest_before['sensor_1']
            return result
            
        # If we only have data after target time
        if not closest_before and closest_after:
            result = {'sensor_0': None, 'sensor_1': None}
            if 'sensor_0' in closest_after:
                result['sensor_0'] = closest_after['sensor_0']
            if 'sensor_1' in closest_after:
                result['sensor_1'] = closest_after['sensor_1']
            return result
            
        # Interpolate between two points
        if closest_before and closest_after:
            t1 = closest_before['timestamp']
            t2 = closest_after['timestamp']
            alpha = (target_time - t1) / (t2 - t1)
            
            result = {'sensor_0': None, 'sensor_1': None}  # type: dict
            
            # Interpolate sensor data
            for sensor_key in ['sensor_0', 'sensor_1']:
                if sensor_key in closest_before and sensor_key in closest_after:
                    s1_data = closest_before[sensor_key]
                    s2_data = closest_after[sensor_key]
                    
                    # Check both data points are not None before interpolating
                    if s1_data is not None and s2_data is not None:
                        result[sensor_key] = {
                            'diff': s1_data['diff'] + alpha * (s2_data['diff'] - s1_data['diff']),  # type: ignore
                            'res_force': s1_data['res_force'] + alpha * (s2_data['res_force'] - s1_data['res_force'])  # type: ignore
                        }
                    elif s1_data is not None:
                        result[sensor_key] = s1_data
                    elif s2_data is not None:
                        result[sensor_key] = s2_data
                elif sensor_key in closest_before and closest_before[sensor_key] is not None:
                    result[sensor_key] = closest_before[sensor_key]
                elif sensor_key in closest_after and closest_after[sensor_key] is not None:
                    result[sensor_key] = closest_after[sensor_key]
                    
            return result
            
        return {'sensor_0': None, 'sensor_1': None}

    # ========= context manager ===========
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    # ========= async env API ===========
    def get_obs(self) -> dict:
        "observation dict"
        assert self.is_ready
        
        # ⏱️ 性能监测：整体耗时
        t_start_get_obs = time.time()

        # get data
        # 30 Hz, camera_receive_timestamp
        t_camera_start = time.time()
        k = math.ceil(self.n_obs_steps * (self.video_capture_fps / self.frequency))
        self.last_realsense_data = self.realsense.get(
            k=k, 
            out=self.last_realsense_data)
        t_camera_elapsed = time.time() - t_camera_start

        # 125 hz, robot_receive_timestamp
        t_robot_start = time.time()
        last_robot_data = self.robot.get_all_state()
        t_robot_elapsed = time.time() - t_robot_start
        # both have more than n_obs_steps data

        # align camera obs timestamps
        t_align_start = time.time()
        dt = 1 / self.frequency
        last_timestamp = np.max([x['timestamp'][-1] for x in self.last_realsense_data.values()])
        obs_align_timestamps = last_timestamp - (np.arange(self.n_obs_steps)[::-1] * dt)

        camera_obs = dict()
        for camera_idx, value in self.last_realsense_data.items():
            this_timestamps = value['timestamp']
            this_idxs = list()
            for t in obs_align_timestamps:
                is_before_idxs = np.nonzero(this_timestamps < t)[0]
                this_idx = 0
                if len(is_before_idxs) > 0:
                    this_idx = is_before_idxs[-1]
                this_idxs.append(this_idx)
            # remap key
            camera_obs[f'camera_{camera_idx}'] = value['color'][this_idxs]

        # align robot obs
        robot_timestamps = last_robot_data['robot_receive_timestamp']
        this_timestamps = robot_timestamps
        this_idxs = list()
        for t in obs_align_timestamps:
            is_before_idxs = np.nonzero(this_timestamps < t)[0]
            this_idx = 0
            if len(is_before_idxs) > 0:
                this_idx = is_before_idxs[-1]
            this_idxs.append(this_idx)

        robot_obs_raw = dict()
        for k, v in last_robot_data.items():
            if k in self.obs_key_map:
                robot_obs_raw[self.obs_key_map[k]] = v
        
        # Add gripper position with accurate timestamp alignment
        # Get gripper position for each robot timestamp
        t_gripper_start = time.time()
        gripper_positions = []
        for ts in robot_timestamps:
            gripper_pos = self._get_gripper_position_at_time(ts)
            gripper_positions.append(gripper_pos)
        # Reshape to (N, 1) for consistency with config shape [1]
        robot_obs_raw['robot_gripper'] = np.array(gripper_positions).reshape(-1, 1)
        t_gripper_elapsed = time.time() - t_gripper_start
        
        # Debug print gripper positions occasionally (降低频率)
        if hasattr(self, '_obs_call_count'):
            self._obs_call_count += 1
        else:
            self._obs_call_count = 0
        
        if self._obs_call_count % 200 == 0:  # 降低到每200次调用打印一次（约20秒 @ 10Hz）
            print(f"[get_obs] Gripper positions (min/max/mean): {np.min(gripper_positions):.1f} / {np.max(gripper_positions):.1f} / {np.mean(gripper_positions):.1f}")
            # 移除 recent history 打印，减少输出
        
        # Add tactile sensor data with timestamp alignment (if available)
        t_tactile_start = time.time()
        if self.tactile_monitor is not None:
            try:
                n_timestamps = len(robot_timestamps)
                
                # 🚀 优化：直接使用缓存的最新触觉数据，避免查询历史
                # 触觉传感器30Hz采样，对于10Hz控制循环来说，使用最新值即可
                with self.tactile_cache_lock:
                    cached_sensor_0 = self.tactile_cache['sensor_0']
                    cached_sensor_1 = self.tactile_cache['sensor_1']
                
                # 为所有时间戳使用相同的最新触觉数据（无需插值）
                # 原因：触觉数据变化相对较慢，30Hz采样已足够
                tactile_data_list = []
                for i in range(n_timestamps):
                    tactile_data_list.append({
                        'sensor_0': cached_sensor_0,
                        'sensor_1': cached_sensor_1
                    })
                
                # Process sensor 0 data (only force, diff images are stored as video)
                sensor_0_available = any(td['sensor_0'] is not None for td in tactile_data_list)
                if sensor_0_available:
                    # 不再存储diff图像到zarr，只存储力数据
                    tactile_force_0_list = []
                    for td in tactile_data_list:
                        if td['sensor_0'] is not None:
                            tactile_force_0_list.append(td['sensor_0']['res_force'])  # type: ignore
                        else:
                            # Use zeros if no data available (6D force: Fx,Fy,Fz,Mx,My,Mz)
                            tactile_force_0_list.append(np.zeros(6, dtype=np.float32))
                    
                    robot_obs_raw['tactile_force_0'] = np.array(tactile_force_0_list)
                
                # Process sensor 1 data (only force, diff images are stored as video)
                sensor_1_available = any(td['sensor_1'] is not None for td in tactile_data_list)
                if sensor_1_available:
                    # 不再存储diff图像到zarr，只存储力数据
                    tactile_force_1_list = []
                    for td in tactile_data_list:
                        if td['sensor_1'] is not None:
                            tactile_force_1_list.append(td['sensor_1']['res_force'])  # type: ignore
                        else:
                            # Use zeros if no data available (6D force)
                            tactile_force_1_list.append(np.zeros(6, dtype=np.float32))
                    
                    robot_obs_raw['tactile_force_1'] = np.array(tactile_force_1_list)
                    
            except Exception as e:
                import traceback
                print(f"⚠ Error collecting tactile data: {e}")
                print(f"Traceback: {traceback.format_exc()}")
        
        t_tactile_elapsed = time.time() - t_tactile_start if self.tactile_monitor is not None else 0.0

        robot_obs = dict()
        for k, v in robot_obs_raw.items():
            robot_obs[k] = v[this_idxs]

        # accumulate obs
        # 在此将完整的状态记录下来
        if self.obs_accumulator is not None:
            self.obs_accumulator.put(
                robot_obs_raw,
                robot_timestamps
            )

        # return obs
        obs_data = dict(camera_obs)
        obs_data.update(robot_obs)
        obs_data['timestamp'] = obs_align_timestamps
        
        # ⏱️ 总耗时统计
        t_total_elapsed = time.time() - t_start_get_obs
        t_align_elapsed = time.time() - t_align_start - t_gripper_elapsed - t_tactile_elapsed
        
        # 每10次调用打印一次性能数据（约1秒 @ 10Hz）
        if not hasattr(self, '_perf_call_count'):
            self._perf_call_count = 0
        self._perf_call_count += 1
        
        if self._perf_call_count % 10 == 0:
            print(f"\n⏱️  [PERFORMANCE] get_obs() timing breakdown:")
            print(f"   Camera:  {t_camera_elapsed*1000:6.2f}ms")
            print(f"   Robot:   {t_robot_elapsed*1000:6.2f}ms")
            print(f"   Align:   {t_align_elapsed*1000:6.2f}ms")
            print(f"   Gripper: {t_gripper_elapsed*1000:6.2f}ms")
            if self.tactile_monitor is not None:
                print(f"   Tactile: {t_tactile_elapsed*1000:6.2f}ms")
            print(f"   TOTAL:   {t_total_elapsed*1000:6.2f}ms")
            if t_total_elapsed > 0.05:  # 超过50ms警告
                print(f"   ⚠️  WARNING: get_obs() took {t_total_elapsed*1000:.1f}ms (>50ms)")
        
        return obs_data
    
    def exec_actions(self, 
            actions: np.ndarray, 
            timestamps: np.ndarray, 
            stages: Optional[np.ndarray]=None):
        assert self.is_ready
        if not isinstance(actions, np.ndarray):
            actions = np.array(actions)
        if not isinstance(timestamps, np.ndarray):
            timestamps = np.array(timestamps)
        if stages is None:
            stages = np.zeros_like(timestamps, dtype=np.int64)
        elif not isinstance(stages, np.ndarray):
            stages = np.array(stages, dtype=np.int64)

        # convert action to pose
        receive_time = time.time()
        is_new = timestamps > receive_time
        new_actions = actions[is_new]
        new_timestamps = timestamps[is_new]
        new_stages = stages[is_new]

        # schedule waypoints
        for i in range(len(new_actions)):
            self.robot.schedule_waypoint(
                pose=new_actions[i],
                target_time=new_timestamps[i]
            )
        
        # record actions
        if self.action_accumulator is not None:
            self.action_accumulator.put(
                new_actions,
                new_timestamps
            )
        if self.stage_accumulator is not None:
            self.stage_accumulator.put(
                new_stages,
                new_timestamps
            )
    
    def exec_joint_actions(self, 
            joints: np.ndarray, 
            timestamps: np.ndarray, 
            stages: Optional[np.ndarray]=None,
            gripper: Optional[np.ndarray]=None):
        assert self.is_ready
        
        # ⏱️ 性能监测：整体耗时
        t_start_exec = time.time()
        
        if not isinstance(joints, np.ndarray):
            joints = np.array(joints)
        if not isinstance(timestamps, np.ndarray):
            timestamps = np.array(timestamps)
        if stages is None:
            stages = np.zeros_like(timestamps, dtype=np.int64)
        elif not isinstance(stages, np.ndarray):
            stages = np.array(stages, dtype=np.int64)
        if gripper is not None and not isinstance(gripper, np.ndarray):
            gripper = np.array(gripper)

        # convert action to joints
        receive_time = time.time()
        is_new = timestamps > receive_time
        new_joints = joints[is_new]
        new_timestamps = timestamps[is_new]
        new_stages = stages[is_new]
        
        if len(new_joints) == 0:
            return

        # 传递当前episode_id给robot controller
        current_episode_id = self.replay_buffer.n_episodes if self.obs_accumulator is not None else None
        
        # 为所有新的关节命令调度航点
        t_schedule_start = time.time()
        for i in range(len(new_joints)):
            self.robot.schedule_joint_waypoint(
                joints=new_joints[i],
                target_time=new_timestamps[i],
                episode_id=current_episode_id
            )
        t_schedule_elapsed = time.time() - t_schedule_start
        
        # Execute gripper action if provided (只执行最新的夹爪命令)
        t_gripper_start = time.time()
        if gripper is not None:
            # 映射gripper值：从[0,1]映射到[0,1000]
            # GELLO: 0=关闭, 1=打开
            # 实际夹爪: 0=关闭, 1000=打开
            latest_gripper = gripper[is_new][-1]  # 取最新的夹爪值
            gripper_pos = int(latest_gripper * 1000)  # 映射到[0,1000]
            gripper_pos = np.clip(gripper_pos, 0, 1000)  # 确保在范围内
            
            # � 异步发送夹爪命令：不阻塞主循环
            # 如果队列满了（有旧命令），先清空再放入新命令
            try:
                self.gripper_command_queue.get_nowait()  # 清空旧命令
            except:
                pass
            
            try:
                self.gripper_command_queue.put_nowait(gripper_pos)  # 放入新命令
            except:
                pass  # 队列满了就跳过
        t_gripper_elapsed = time.time() - t_gripper_start

        
        # record actions as poses (computed from joints)
        # ⚠️ 重要：记录所有接收到的动作样本（用于训练数据）
        # 执行时只用最新的（避免延迟），但记录所有用于模仿学习训练
        t_fk_start = time.time()
        base_poses = np.array([ur7e_fk(j) for j in new_joints])
        t_fk_elapsed = time.time() - t_fk_start

        if gripper is not None:
            # Combine poses and gripper into 7D action
            # gripper值已经是0-1范围，需要映射到0-1000
            new_gripper_mapped = gripper[is_new] * 1000
            actions_7d = np.column_stack([base_poses, new_gripper_mapped])
        else:
            actions_7d = base_poses

        # 在此将末端位姿和夹爪位置一起记录
        if self.action_accumulator is not None:
            self.action_accumulator.put(
                actions_7d,
                new_timestamps
            )
        if self.stage_accumulator is not None:
            self.stage_accumulator.put(
                new_stages,
                new_timestamps
            )
        
        # ⏱️ 总耗时统计
        t_total_exec = time.time() - t_start_exec
        
        # 每10次调用打印一次性能数据
        if not hasattr(self, '_exec_call_count'):
            self._exec_call_count = 0
        self._exec_call_count += 1
        
        if self._exec_call_count % 10 == 0:
            print(f"\n⏱️  [PERFORMANCE] exec_joint_actions() timing breakdown:")
            print(f"   Schedule waypoints: {t_schedule_elapsed*1000:6.2f}ms ({len(new_joints)} joints)")
            print(f"   Gripper command:    {t_gripper_elapsed*1000:6.2f}ms")
            print(f"   Forward kinematics: {t_fk_elapsed*1000:6.2f}ms")
            print(f"   TOTAL:              {t_total_exec*1000:6.2f}ms")
            if t_total_exec > 0.02:  # 超过20ms警告
                print(f"   ⚠️  WARNING: exec_joint_actions() took {t_total_exec*1000:.1f}ms (>20ms)")

    def get_robot_state(self):
        return self.robot.get_state()

    # recording API
    def start_episode(self, start_time=None):
        "Start recording and return first obs"
        if start_time is None:
            start_time = time.time()
        self.start_time = start_time

        assert self.is_ready

        # prepare recording stuff
        episode_id = self.replay_buffer.n_episodes
        this_video_dir = self.video_dir.joinpath(str(episode_id))
        this_video_dir.mkdir(parents=True, exist_ok=True)
        n_cameras = self.realsense.n_cameras
        video_paths = list()
        for i in range(n_cameras):
            video_paths.append(
                str(this_video_dir.joinpath(f'{i}.mp4').absolute()))
        
        # start recording on realsense
        self.realsense.restart_put(start_time=start_time)
        self.realsense.start_recording(video_path=video_paths, start_time=start_time)
        
        # start recording tactile sensors
        if self.tactile_monitor is not None:
            tactile_video_paths = [
                str(this_video_dir.joinpath('tactile_0.mp4').absolute()),
                str(this_video_dir.joinpath('tactile_1.mp4').absolute())
            ]
            self.tactile_monitor.start_recording(
                video_paths=tactile_video_paths,
                start_time=start_time
            )

        # create accumulators
        self.obs_accumulator = TimestampObsAccumulator(
            start_time=start_time,
            dt=1/self.frequency
        )
        self.action_accumulator = TimestampActionAccumulator(
            start_time=start_time,
            dt=1/self.frequency
        )
        self.stage_accumulator = TimestampActionAccumulator(
            start_time=start_time,
            dt=1/self.frequency
        )
        
        # ✅ 在start_episode时就启动TCP力记录，使用相同的start_time
        # 这样可以确保TCP力和观测数据从完全相同的时间点开始
        if hasattr(self.robot, 'tcp_force_episode_start_event'):
            # 设置TCP力记录的开始时间（与obs_accumulator相同）
            if hasattr(self.robot, 'tcp_force_episode_start_timestamp'):
                self.robot.tcp_force_episode_start_timestamp.value = start_time
            self.robot.tcp_force_episode_start_event.set()
            print(f'[RealEnv] 🟢 TCP force recording started at {start_time:.3f} (synced with episode start)')
        
        # 标记TCP力记录已启动
        self.tcp_force_recording_started = True
        self.current_episode_id = episode_id  # 保存当前episode ID
        
        print(f'Episode {episode_id} started!')
    
    def end_episode(self):
        "Stop recording"
        assert self.is_ready
        
        # stop video recorder
        self.realsense.stop_recording()
        
        # stop tactile video recording
        if self.tactile_monitor is not None:
            self.tactile_monitor.stop_recording()

        if self.obs_accumulator is not None:
            # recording
            assert self.action_accumulator is not None
            assert self.stage_accumulator is not None

            # Since the only way to accumulate obs and action is by calling
            # get_obs and exec_actions, which will be in the same thread.
            # We don't need to worry new data come in here.
            obs_data = self.obs_accumulator.data
            obs_timestamps = self.obs_accumulator.timestamps

            actions = self.action_accumulator.actions
            action_timestamps = self.action_accumulator.actual_timestamps  # 使用实际时间戳而非网格时间戳
            stages = self.stage_accumulator.actions
            
            # 使用线性插值将action对齐到observation时间戳
            # 这样可以避免最近邻导致的跳变问题
            n_steps = len(obs_timestamps)
            if n_steps > 0 and len(actions) > 0:
                print(f'[RealEnv] 📐 Linear interpolation: {len(actions)} action samples -> {n_steps} aligned actions')
                print(f'[RealEnv]    Action timestamp range: {action_timestamps[0]:.3f} - {action_timestamps[-1]:.3f}')
                print(f'[RealEnv]    Obs timestamp range: {obs_timestamps[0]:.3f} - {obs_timestamps[-1]:.3f}')
                
                # 对action的每个维度进行线性插值
                action_aligned = np.zeros((n_steps, actions.shape[1]), dtype=actions.dtype)
                
                for dim in range(actions.shape[1]):
                    # 使用numpy的interp进行1D线性插值
                    action_aligned[:, dim] = np.interp(
                        obs_timestamps,           # 目标时间戳（observation的时间）
                        action_timestamps,        # 源时间戳（action的实际时间）
                        actions[:, dim],          # 源数据
                        left=actions[0, dim],     # 外插：使用第一个值
                        right=actions[-1, dim]    # 外插：使用最后一个值
                    )
                
                # 计算插值前后的最大变化，验证平滑性
                max_diffs = []
                for dim in range(min(6, actions.shape[1])):  # 只检查前6个维度(位姿)
                    diff = np.abs(np.diff(action_aligned[:, dim]))
                    max_diffs.append(diff.max())
                print(f'[RealEnv]    Max action changes after interpolation: pos=[{max_diffs[0]:.4f}, {max_diffs[1]:.4f}, {max_diffs[2]:.4f}] rot=[{max_diffs[3]:.4f}, {max_diffs[4]:.4f}, {max_diffs[5]:.4f}]')
                
                # Stage也使用最近邻（因为是离散值，不适合插值）
                stage_aligned = np.zeros(n_steps, dtype=stages.dtype)
                for i, ts in enumerate(obs_timestamps):
                    # 找到最近的stage时间戳
                    idx = np.argmin(np.abs(action_timestamps - ts))
                    stage_aligned[i] = stages[idx]
                
                episode = dict()
                episode['timestamp'] = obs_timestamps
                episode['action'] = action_aligned
                episode['stage'] = stage_aligned
                for key, value in obs_data.items():
                    episode[key] = value[:n_steps]
                
                # ⚠️ 关键：必须在调用robot.end_episode()之前设置结束时间戳
                # 使用最后一个观测的时间戳作为TCP力记录的截止时间
                end_timestamp = obs_timestamps[-1]
                if hasattr(self.robot, 'tcp_force_episode_end_timestamp'):
                    self.robot.tcp_force_episode_end_timestamp.value = end_timestamp
                    print(f'[RealEnv] ⏱️  TCP force end timestamp set to {end_timestamp:.3f} (last obs timestamp)')
                    print(f'[RealEnv] 📊 Episode duration: {end_timestamp - obs_timestamps[0]:.3f}s')
                
                # 通知robot controller记录TCP力的episode_ends（必须在设置时间戳之后）
                episode_id = self.replay_buffer.n_episodes  # 先获取episode_id
                print(f'[RealEnv] 🛑 Notifying robot controller: end_episode() for episode {episode_id} at {time.time():.3f}')
                if hasattr(self.robot, 'end_episode'):
                    self.robot.end_episode()
                
                # 保存episode数据（在TCP force记录完成后）
                self.replay_buffer.add_episode(episode, compressors='disk')
                episode_id = self.replay_buffer.n_episodes - 1
                print(f'Episode {episode_id} saved!')
            
            self.obs_accumulator = None
            self.action_accumulator = None
            self.stage_accumulator = None
            # 重置TCP力记录标志，为下一个episode做准备
            self.tcp_force_recording_started = False
            

    def drop_episode(self):
        self.end_episode()
        self.replay_buffer.drop_episode()
        episode_id = self.replay_buffer.n_episodes
        this_video_dir = self.video_dir.joinpath(str(episode_id))
        if this_video_dir.exists():
            shutil.rmtree(str(this_video_dir))
        print(f'Episode {episode_id} dropped!')
    
    def zero_ft_sensor(self):
        """
        校准力传感器，将当前读数归零
        """
        return self.robot.zero_ft_sensor()

    def exec_gripper_action(self, pos):
        """
        Execute gripper action by setting position (thread-safe).
        """
        with self.gripper_serial_lock:
            self.gripper.set_pos(pos)

