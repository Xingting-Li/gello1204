#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys

# 设置环境变量以避免Qt问题（在导入任何库之前）
# 使用offscreen避免Qt xcb插件加载失败
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'

# Force OpenCV to not use Qt for highgui
import cv2
cv2.setNumThreads(1)

"""
Usage:
(robodiff)$ python demo_real_robot.py -o <demo_save_dir> --robot_ip <ip_of_ur5>

Robot movement:
Move your SpaceMouse to move the robot EEF (locked in xy plane).
Press SpaceMouse right button to unlock z axis.
Press SpaceMouse left button to enable rotation axes.

Recording control:
Click the opencv window (make sure it's in focus).
Press "C" to start recording.
Press "S" to stop recording.
Press "Q" to exit program.
Press "Backspace" to delete the previously recorded episode.
"""

# %%
import time
import queue
from multiprocessing.managers import SharedMemoryManager
import click
import cv2
import numpy as np
import scipy.spatial.transform as st
from diffusion_policy.real_world.my_real_env_force import RealEnv
from diffusion_policy.real_world.small_arm_force import SmallArm  # Replace Spacemouse
from diffusion_policy.common.precise_sleep import precise_wait
from diffusion_policy.real_world.keystroke_counter import (
    KeystrokeCounter, Key, KeyCode
)

@click.command()
@click.option('--output', '-o', required=True, help="Directory to save demonstration dataset.")
@click.option('--robot_ip', '-ri', required=True, help="UR5's IP address e.g. 192.168.0.204")
@click.option('--vis_camera_idx', default=0, type=int, help="Which RealSense camera to visualize (when using single camera mode).")
@click.option('--multi_camera_vis', default=True, type=bool, help="Whether to show all cameras in a grid layout (True) or single camera (False).")
@click.option('--init_joints',default=True, help="Whether to initialize robot joint configuration in the beginning.")
@click.option('--frequency', '-f', default=10, type=float, help="Control frequency in Hz.")
@click.option('--command_latency', '-cl', default=0.01, type=float, help="Latency between receiving SapceMouse command to executing on Robot in Sec.")
@click.option('--tcp_force_log_dir', default=None, type=str, help="Directory to save high-frequency TCP force logs (120Hz). If None, will use output/tcp_force.")
@click.option('--tcp_force_frequency', default=60, type=int, help="TCP force logging frequency in Hz (default: 120).")
def main(output, robot_ip, vis_camera_idx, init_joints, frequency, command_latency, tcp_force_log_dir, tcp_force_frequency, multi_camera_vis):
    dt = 1/frequency
    
    # 如果没有指定tcp_force_log_dir，默认使用output目录（与replay_buffer.zarr同级）
    if tcp_force_log_dir is None:
        tcp_force_log_dir = output
        print("TCP force logging enabled: {} @ {}Hz".format(tcp_force_log_dir, tcp_force_frequency))
    
    # 创建关节电流反馈队列（用于从robot传递给small_arm）
    current_feedback_queue = queue.Queue(maxsize=100)
    
    with SharedMemoryManager() as shm_manager:
        with KeystrokeCounter() as key_counter, \
            SmallArm(
                shm_manager=shm_manager,
                current_feedback_queue=current_feedback_queue,  # 传递队列给small_arm
                use_gello=True,  # 启用GELLO
                gello_port=None,  # 自动检测端口（会自动使用/dev/ttyUSB0作为控制）
                frequency=frequency  # 使用与主程序相同的频率
            ) as sm, \
            RealEnv(
                output_dir=output, 
                robot_ip=robot_ip, 
                # recording resolution
                obs_image_resolution=(640,480),
                frequency=frequency,
                init_joints=init_joints,
                enable_multi_cam_vis=True,
                record_raw_video=True,
                # number of threads per camera view for video recording (H.264)
                thread_per_video=3,
                # video recording quality, lower is better (but slower).
                video_crf=21,
                shm_manager=shm_manager,
                # 指定两个D435相机的序列号
                camera_serial_numbers=['134722070414', '215222077435'],
                # TCP力高频记录
                tcp_force_log_dir=tcp_force_log_dir,
                tcp_force_log_frequency=tcp_force_frequency,
                # 关节电流反馈队列
                current_feedback_queue=current_feedback_queue
            ) as env:
            cv2.setNumThreads(1)

            # realsense exposure - 提高亮度
            # 选项1: 中等亮度 (推荐开始)
            env.realsense.set_exposure(exposure=250, gain=30)
            # 选项2: 更亮 (如果选项1不够亮，取消注释下面这行)
            # env.realsense.set_exposure(exposure=350, gain=50)
            # 选项3: 最亮 (室内暗环境)
            # env.realsense.set_exposure(exposure=400, gain=60)
            
            # realsense white balance
            env.realsense.set_white_balance(white_balance=5900)

            time.sleep(1.0)
            
            # 力传感器校准初始化
            print('=' * 60)
            print('正在校准力传感器...')
            print('请确保机械臂处于自由状态，没有外力作用')
            time.sleep(2.0)  # 给用户2秒时间看到提示
            
            if env.zero_ft_sensor():
                print('✓ 力传感器校准成功！')
            else:
                print('✗ 力传感器校准失败，继续运行但力数据可能不准确')
            
            time.sleep(0.5)
            print('=' * 60)
            
            print('Ready!')
            print('=' * 60)
            print('控制说明:')
            print('  GELLO设备会自动开始读取，直接移动GELLO即可控制UR机械臂')
            print('  键盘 "C" - 开始录制')
            print('  键盘 "S" - 停止录制')
            print('  键盘 "Q" - 退出程序')
            print('  空格键  - 切换stage')
            print('=' * 60)
            
            state = env.get_robot_state()
            target_pose = state['TargetTCPPose']
            t_start = time.monotonic()
            iter_idx = 0
            stop = False
            is_recording = False
            
            while not stop:
                # calculate timing
                t_cycle_end = t_start + (iter_idx + 1) * dt
                t_sample = t_cycle_end - command_latency
                # 确保target_time在未来（至少比当前时间大一个控制周期）
                # 使用2*dt而不是1*dt作为安全边界，避免时间戳断言错误
                t_command_target = t_cycle_end + 2 * dt

                # pump obs
                obs = env.get_obs()

                # handle key presses
                press_events = key_counter.get_press_events()
                for key_stroke in press_events:
                    if key_stroke == KeyCode(char='q'):
                        # Exit program
                        stop = True
                    elif key_stroke == KeyCode(char='c'):
                        # Start recording
                        env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                        key_counter.clear()
                        is_recording = True
                        print('Recording!')
                    elif key_stroke == KeyCode(char='s'):
                        # Stop recording
                        env.end_episode()
                        key_counter.clear()
                        is_recording = False
                        print('Stopped.')
                    elif key_stroke == Key.backspace:
                        # Delete the most recent recorded episode
                        if click.confirm('Are you sure to drop an episode?'):
                            env.drop_episode()
                            key_counter.clear()
                            is_recording = False
                        # delete
                stage = key_counter[Key.space]

                # visualize
                # Check if we should use multi-camera visualization
                n_cameras = len(env.realsense.cameras)
                if multi_camera_vis and n_cameras > 1:
                    # Multi-camera visualization
                    vis_data = env.realsense.get_vis()
                    color_frames = vis_data['color'][-1]  # Get the latest frame (N, H, W, C)
                    
                    # Calculate optimal grid layout
                    from diffusion_policy.common.cv2_util import optimal_row_cols
                    rw, rh, n_cols, n_rows = optimal_row_cols(
                        n_cameras=n_cameras,
                        in_wh_ratio=color_frames.shape[2] / color_frames.shape[1],  # W/H ratio
                        max_resolution=(1280, 720)  # Reasonable max resolution for display
                    )
                    
                    # Create grid canvas
                    grid_h = rh * n_rows
                    grid_w = rw * n_cols
                    vis_img = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
                    
                    # Place each camera in the grid
                    for i in range(min(n_cameras, n_rows * n_cols)):
                        row = i // n_cols
                        col = i % n_cols
                        
                        # Resize camera frame to fit grid cell
                        frame = color_frames[i]
                        resized_frame = cv2.resize(frame, (rw, rh))
                        
                        # 确保是3通道图像
                        if len(resized_frame.shape) == 2:
                            # 灰度图转RGB
                            resized_frame = cv2.cvtColor(resized_frame, cv2.COLOR_GRAY2BGR)
                        elif resized_frame.shape[2] == 3:
                            # RGB转BGR for OpenCV
                            resized_frame = resized_frame[:, :, ::-1]
                        
                        # Place in grid
                        y_start = row * rh
                        y_end = y_start + rh
                        x_start = col * rw
                        x_end = x_start + rw
                        vis_img[y_start:y_end, x_start:x_end] = resized_frame
                    
                else:
                    # Single camera visualization (original logic)
                    vis_img = obs['camera_{}'.format(vis_camera_idx)][-1,:,:,::-1].copy()
                
                episode_id = env.replay_buffer.n_episodes
                text = 'Episode: {}, Stage: {}'.format(episode_id, stage)
                if is_recording:
                    text += ', Recording!'
                cv2.putText(
                    vis_img,
                    text,
                    (10,30),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=1,
                    thickness=2,
                    color=(255,255,255)
                )

                # 禁用GUI可视化，改用文本状态输出
                # 原因：cv2.imshow()在offscreen模式下会导致Qt插件崩溃
                # 如需可视化，建议使用my_real_robot_force_headless.py并查看保存的视频
                if iter_idx % (int(frequency) * 10) == 0:  # 降低到每10秒打印一次
                    print("[Status] Episode: {}, Stage: {}, Recording: {}, Iter: {}".format(
                        episode_id, stage, is_recording, iter_idx))

                precise_wait(t_sample)
                
                # ⏱️ 控制循环耗时监测（从采样后开始计时，不包括wait时间）
                t_loop_start = time.time()
                
                # get teleop command
                t_get_cmd_start = time.time()
                joint_state = sm.get_joint_state()
                # joint_state now has 7 values: 6 joints + 1 gripper
                joints = joint_state[:6]
                gripper_pos = joint_state[6]
                t_get_cmd_elapsed = time.time() - t_get_cmd_start

                # execute teleop command
                t_exec_start = time.time()
                env.exec_joint_actions(
                    joints=np.array([joints]), 
                    timestamps=np.array([t_command_target-time.monotonic()+time.time()]),
                    stages=np.array([stage]),
                    gripper=np.array([gripper_pos]))
                t_exec_elapsed = time.time() - t_exec_start
                
                # ⏱️ 循环总耗时（不包括前面的wait）
                t_loop_total = time.time() - t_loop_start
                
                # 每10次循环打印一次性能统计
                if iter_idx % 10 == 0:
                    # 使用monotonic时间计算剩余时间（与循环一致）
                    t_wait_remaining = t_cycle_end - time.monotonic()
                    print(f"\n⏱️  [MAIN LOOP] Iteration {iter_idx} timing:")
                    print(f"   Get command:    {t_get_cmd_elapsed*1000:6.2f}ms")
                    print(f"   Exec actions:   {t_exec_elapsed*1000:6.2f}ms")
                    print(f"   Loop total:     {t_loop_total*1000:6.2f}ms (actual work)")
                    print(f"   Wait remaining: {t_wait_remaining*1000:6.2f}ms (until next cycle)")
                    print(f"   Expected cycle: {dt*1000:6.2f}ms ({frequency}Hz)")
                    
                    # 警告：如果实际工作时间超过周期的50%
                    if t_loop_total > dt * 0.5:
                        print(f"   ⚠️  WARNING: Work time {t_loop_total*1000:.1f}ms (>{dt*0.5*1000:.1f}ms, 50% of cycle)")
                    
                    # 严重警告：如果wait remaining为负（超时）
                    if t_wait_remaining < 0:
                        print(f"   🚨 CRITICAL: Missed deadline by {abs(t_wait_remaining)*1000:.1f}ms!")
                
                precise_wait(t_cycle_end)
                iter_idx += 1

# %%
if __name__ == '__main__':
    main()
