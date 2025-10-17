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
from diffusion_policy.real_world.rtde_interpolation_controller import RTDEInterpolationController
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
    # timestamps
    'step_idx': 'step_idx',
    'timestamp': 'timestamp'
}


class OptimizedGripperReader:
    """Optimized gripper reader with reduced latency for AG95"""

    def __init__(self, gripper, sleep_time=0.01):
        self.gripper = gripper
        self.sleep_time = sleep_time
        self.last_pos = None
        self.last_time = None

    def read_pos_fast(self):
        """Read position with reduced sleep time"""
        # Temporarily reduce sleep in read_uart
        original_sleep = self.gripper.read_uart.__globals__['time'].sleep
        def fast_sleep(t):
            if t == 0.08:  # Only reduce the hardcoded sleep
                time.sleep(self.sleep_time)
            else:
                original_sleep(t)

        # Monkey patch sleep temporarily
        self.gripper.read_uart.__globals__['time'].sleep = fast_sleep
        try:
            pos = self.gripper.read_pos()
            timestamp = time.time()
            self.last_pos = pos
            self.last_time = timestamp
            return pos, timestamp
        finally:
            # Restore original sleep
            self.gripper.read_uart.__globals__['time'].sleep = original_sleep

    def read_pos_cached(self, max_age=0.05):
        """Read position with caching to reduce serial calls"""
        current_time = time.time()
        if self.last_time and (current_time - self.last_time) < max_age:
            return self.last_pos, self.last_time
        return self.read_pos_fast()


class TactileSensorMonitor:
    """Non-blocking tactile sensor monitor with dual sensors"""
    
    def __init__(self, sensor_ids=['OG000335', 'OG000410']):
        """
        Initialize dual tactile sensors.
        Args:
            sensor_ids: List of two sensor IDs [sensor_0_id, sensor_1_id]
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
        
        # Initialize sensors
        try:
            self.sensor_0 = Sensor.create(sensor_ids[0])  # type: ignore
            self.sensor_1 = Sensor.create(sensor_ids[1])  # type: ignore
            print(f"✓ Tactile sensors initialized: {sensor_ids}")
        except Exception as e:
            print(f"⚠ Warning: Failed to initialize tactile sensors: {e}")
    
    def read_sensors(self):
        """
        Read data from both sensors and return synchronized data.
        Returns:
            dict: {
                'sensor_0': {'diff': ndarray, 'res_force': ndarray [6], 'timestamp': float},
                'sensor_1': {'diff': ndarray, 'res_force': ndarray [6], 'timestamp': float}
            }
        """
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
    
    def release(self):
        """Release sensor resources"""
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
    Forward kinematics for UR7E.
    joints: [q1, q2, q3, q4, q5, q6] in radians
    Returns: [x, y, z, rx, ry, rz] (position in m, rotvec)
    """
    q1, q2, q3, q4, q5, q6 = joints
    
    # UR7E DH parameters (same as UR5)
    d1 = 0.089159
    a2 = -0.42500
    a3 = -0.39225
    d4 = 0.10915
    d5 = 0.09465
    d6 = 0.0823
    
    # Transformation matrices
    T01 = np.array([
        [np.cos(q1), -np.sin(q1), 0, 0],
        [np.sin(q1), np.cos(q1), 0, 0],
        [0, 0, 1, d1],
        [0, 0, 0, 1]
    ])
    
    T12 = np.array([
        [np.cos(q2), -np.sin(q2), 0, a2*np.cos(q2)],
        [0, 0, 1, a2*np.sin(q2)],
        [-np.sin(q2), -np.cos(q2), 0, 0],
        [0, 0, 0, 1]
    ])
    
    T23 = np.array([
        [np.cos(q3), -np.sin(q3), 0, a3*np.cos(q3)],
        [0, 0, 1, a3*np.sin(q3)],
        [-np.sin(q3), -np.cos(q3), 0, 0],
        [0, 0, 0, 1]
    ])
    
    T34 = np.array([
        [np.cos(q4), -np.sin(q4), 0, 0],
        [0, 0, 1, d4],
        [-np.sin(q4), -np.cos(q4), 0, 0],
        [0, 0, 0, 1]
    ])
    
    T45 = np.array([
        [np.cos(q5), -np.sin(q5), 0, 0],
        [0, 0, -1, -d5],
        [np.sin(q5), np.cos(q5), 0, 0],
        [0, 0, 0, 1]
    ])
    
    T56 = np.array([
        [np.cos(q6), -np.sin(q6), 0, 0],
        [0, 0, 1, d6],
        [-np.sin(q6), -np.cos(q6), 0, 0],
        [0, 0, 0, 1]
    ])
    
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
            shm_manager=None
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
            get_max_k=max_obs_buffer_size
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
        self.gripper = Gripper(port='/dev/ttyUSB0')  # Adjust port if needed
        # Optimized gripper reader for better performance
        self.gripper_reader = OptimizedGripperReader(self.gripper, sleep_time=0.01)
        # Gripper history buffer for accurate timestamp alignment
        self.gripper_history = deque(maxlen=1000)  # Keep last 1000 samples
        self.gripper_lock = threading.Lock()
        self.gripper_monitor_stop = threading.Event()
        
        # Initialize tactile sensors (if available)
        self.tactile_monitor = None
        if Sensor is not None:
            try:
                self.tactile_monitor = TactileSensorMonitor(
                    sensor_ids=['OG000335', 'OG000410']
                )
            except Exception as e:
                print(f"⚠ Tactile sensors not available: {e}")
        
        # Tactile sensor monitoring
        self.tactile_history = deque(maxlen=1000)  # Keep last 1000 samples
        self.tactile_lock = threading.Lock()
        self.tactile_monitor_stop = threading.Event()
        self.tactile_monitor_thread = None
        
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
        self.realsense.start(wait=False)
        self.robot.start(wait=False)
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.start(wait=False)
            
        # Start gripper monitoring thread
        self._start_gripper_monitor()
        # Start tactile sensor monitoring thread
        self._start_tactile_monitor()
        if wait:
            self.start_wait()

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
        self.realsense.start_wait()
        self.robot.start_wait()
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.start_wait()
    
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
    
    def _stop_gripper_monitor(self):
        """Stop gripper monitoring thread"""
        if self.gripper_monitor_thread is not None and self.gripper_monitor_thread.is_alive():
            self.gripper_monitor_stop.set()
            self.gripper_monitor_thread.join(timeout=1.0)
    
    def _gripper_monitor_loop(self):
        """Background loop that continuously reads gripper position with optimization"""
        while not self.gripper_monitor_stop.is_set():
            try:
                pos, timestamp = self.gripper_reader.read_pos_fast()
                with self.gripper_lock:
                    self.gripper_history.append({
                        'timestamp': timestamp,
                        'position': pos
                    })
            except Exception as e:
                print(f"[GripperMonitor] Error reading gripper: {e}")
            # Sample at 100 Hz
            time.sleep(0.01)
    
    def _get_gripper_position_at_time(self, target_time: float) -> float:
        """
        Get gripper position at specific timestamp using linear interpolation.
        If no history, return current reading.
        """
        with self.gripper_lock:
            if len(self.gripper_history) < 2:
                # Not enough history for interpolation, read current position
                try:
                    pos, _ = self.gripper_reader.read_pos_fast()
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
                    if s0['diff'] is not None and s0['res_force'] is not None:
                        history_entry['sensor_0'] = {
                            'diff': s0['diff'].copy(),  # type: ignore
                            'res_force': s0['res_force'].copy()  # type: ignore
                        }
                
                if 'sensor_1' in tactile_data:
                    s1 = tactile_data['sensor_1']
                    if s1['diff'] is not None and s1['res_force'] is not None:
                        history_entry['sensor_1'] = {
                            'diff': s1['diff'].copy(),  # type: ignore
                            'res_force': s1['res_force'].copy()  # type: ignore
                        }
                
                # Only store if we have data from at least one sensor
                if 'sensor_0' in history_entry or 'sensor_1' in history_entry:
                    with self.tactile_lock:
                        self.tactile_history.append(history_entry)
                        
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
                    
                    result[sensor_key] = {
                        'diff': s1_data['diff'] + alpha * (s2_data['diff'] - s1_data['diff']),  # type: ignore
                        'res_force': s1_data['res_force'] + alpha * (s2_data['res_force'] - s1_data['res_force'])  # type: ignore
                    }
                elif sensor_key in closest_before:
                    result[sensor_key] = closest_before[sensor_key]
                elif sensor_key in closest_after:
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

        # get data
        # 30 Hz, camera_receive_timestamp
        k = math.ceil(self.n_obs_steps * (self.video_capture_fps / self.frequency))
        self.last_realsense_data = self.realsense.get(
            k=k, 
            out=self.last_realsense_data)

        # 125 hz, robot_receive_timestamp
        last_robot_data = self.robot.get_all_state()
        # both have more than n_obs_steps data

        # align camera obs timestamps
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
        gripper_positions = []
        for ts in robot_timestamps:
            gripper_pos = self._get_gripper_position_at_time(ts)
            gripper_positions.append(gripper_pos)
        robot_obs_raw['robot_gripper'] = np.array(gripper_positions)
        
        # Add tactile sensor data with timestamp alignment (if available)
        if self.tactile_monitor is not None:
            try:
                n_timestamps = len(robot_timestamps)
                
                # Get tactile data for each robot timestamp using background thread
                tactile_data_list = []
                for ts in robot_timestamps:
                    tactile_data_at_time = self._get_tactile_data_at_time(ts)
                    tactile_data_list.append(tactile_data_at_time)
                
                # Process sensor 0 data
                sensor_0_available = any(td['sensor_0'] is not None for td in tactile_data_list)
                if sensor_0_available:
                    tactile_diff_0_list = []
                    tactile_force_0_list = []
                    for td in tactile_data_list:
                        if td['sensor_0'] is not None:
                            tactile_diff_0_list.append(td['sensor_0']['diff'])  # type: ignore
                            tactile_force_0_list.append(td['sensor_0']['res_force'])  # type: ignore
                        else:
                            # Use zeros if no data available
                            tactile_diff_0_list.append(np.zeros((16, 16), dtype=np.float32))
                            tactile_force_0_list.append(np.zeros(3, dtype=np.float32))
                    
                    robot_obs_raw['tactile_diff_0'] = np.array(tactile_diff_0_list)
                    robot_obs_raw['tactile_force_0'] = np.array(tactile_force_0_list)
                
                # Process sensor 1 data
                sensor_1_available = any(td['sensor_1'] is not None for td in tactile_data_list)
                if sensor_1_available:
                    tactile_diff_1_list = []
                    tactile_force_1_list = []
                    for td in tactile_data_list:
                        if td['sensor_1'] is not None:
                            tactile_diff_1_list.append(td['sensor_1']['diff'])  # type: ignore
                            tactile_force_1_list.append(td['sensor_1']['res_force'])  # type: ignore
                        else:
                            # Use zeros if no data available
                            tactile_diff_1_list.append(np.zeros((16, 16), dtype=np.float32))
                            tactile_force_1_list.append(np.zeros(3, dtype=np.float32))
                    
                    robot_obs_raw['tactile_diff_1'] = np.array(tactile_diff_1_list)
                    robot_obs_raw['tactile_force_1'] = np.array(tactile_force_1_list)
                    
            except Exception as e:
                print(f"⚠ Error collecting tactile data: {e}")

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

        # schedule waypoints
        for i in range(len(new_joints)):
            self.robot.schedule_joint_waypoint(
                joints=new_joints[i],
                target_time=new_timestamps[i]
            )
            # Execute gripper action if provided
            if gripper is not None:
                gripper_pos = int(gripper[is_new][i])
                self.gripper.set_pos(gripper_pos)
                # Record gripper execution time to history
                actual_time = time.time()
                with self.gripper_lock:
                    self.gripper_history.append({
                        'timestamp': actual_time,
                        'position': gripper_pos
                    })
        
        # record actions as poses (computed from joints)
        base_poses = np.array([ur7e_fk(j) for j in new_joints])
        if gripper is not None:
            # Combine poses and gripper into 7D action
            new_gripper = gripper[is_new]
            actions_7d = np.column_stack([base_poses, new_gripper])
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
        print(f'Episode {episode_id} started!')
    
    def end_episode(self):
        "Stop recording"
        assert self.is_ready
        
        # stop video recorder
        self.realsense.stop_recording()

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
            action_timestamps = self.action_accumulator.timestamps
            stages = self.stage_accumulator.actions
            n_steps = min(len(obs_timestamps), len(action_timestamps))
            if n_steps > 0:
                episode = dict()
                episode['timestamp'] = obs_timestamps[:n_steps]
                episode['action'] = actions[:n_steps]
                episode['stage'] = stages[:n_steps]
                for key, value in obs_data.items():
                    episode[key] = value[:n_steps]
                self.replay_buffer.add_episode(episode, compressors='disk')
                episode_id = self.replay_buffer.n_episodes - 1
                print(f'Episode {episode_id} saved!')
            
            self.obs_accumulator = None
            self.action_accumulator = None
            self.stage_accumulator = None

    def drop_episode(self):
        self.end_episode()
        self.replay_buffer.drop_episode()
        episode_id = self.replay_buffer.n_episodes
        this_video_dir = self.video_dir.joinpath(str(episode_id))
        if this_video_dir.exists():
            shutil.rmtree(str(this_video_dir))
        print(f'Episode {episode_id} dropped!')

    def exec_gripper_action(self, pos):
        """
        Execute gripper action by setting position.
        """
        self.gripper.set_pos(pos)

