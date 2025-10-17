#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Headless version without GUI - for testing on servers without display
"""
import os
import sys
import warnings

# Suppress all GUI warnings
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
warnings.filterwarnings('ignore', category=UserWarning)

import time
try:
    import queue
except ImportError:
    import Queue as queue
from multiprocessing.managers import SharedMemoryManager
import click
import numpy as np
from diffusion_policy.real_world.my_real_env_force import RealEnv, ur7e_fk
from diffusion_policy.real_world.small_arm_force import SmallArm
from diffusion_policy.common.precise_sleep import precise_wait

@click.command()
@click.option('--output', '-o', required=True, help="Directory to save demonstration dataset.")
@click.option('--robot_ip', '-ri', required=True, help="UR5's IP address e.g. 192.168.0.204")
@click.option('--init_joints', '-j', is_flag=True, default=False, help="Whether to initialize robot joint configuration in the beginning.")
@click.option('--frequency', '-f', default=10, type=float, help="Control frequency in Hz.")
@click.option('--command_latency', '-cl', default=0.01, type=float, help="Latency between command to execution in Sec.")
@click.option('--tcp_force_log_dir', default=None, type=str, help="Directory to save high-frequency TCP force logs (120Hz).")
@click.option('--duration', '-d', default=30, type=int, help="Test duration in seconds.")
def main(output, robot_ip, init_joints, frequency, command_latency, tcp_force_log_dir, duration):
    """Headless version for testing without GUI"""
    dt = 1/frequency
    
    print("Starting headless test for {} seconds...".format(duration))
    print("   Robot IP: {}".format(robot_ip))
    print("   Frequency: {} Hz".format(frequency))
    print("   Output: {}".format(output))
    
    current_feedback_queue = queue.Queue(maxsize=100)
    
    with SharedMemoryManager() as shm_manager:
        with SmallArm(
                shm_manager=shm_manager,
                current_feedback_queue=current_feedback_queue
            ) as sm, \
            RealEnv(
                output_dir=output, 
                robot_ip=robot_ip,
                obs_image_resolution=(640,480),
                frequency=frequency,
                init_joints=init_joints,
                enable_multi_cam_vis=False,  # Disable visualization
                record_raw_video=True,
                thread_per_video=3,
                video_crf=21,
                shm_manager=shm_manager,
                # 指定两个D435相机的序列号
                camera_serial_numbers=['134722070414', '215222077435'],
                tcp_force_log_dir=tcp_force_log_dir,
                tcp_force_log_frequency=120,
                current_feedback_queue=current_feedback_queue
            ) as env:
            
            print('Environment initialized, starting data collection...')
            
            # Set camera parameters
            try:
                # 提高亮度 - 与交互版本保持一致
                env.realsense.set_exposure(exposure=250, gain=30)
                env.realsense.set_white_balance(white_balance=5900)
            except Exception as e:
                print("Camera setup warning: {}".format(e))
            
            time.sleep(1.0)
            print('Ready! Starting test loop...')
            
            state = env.get_robot_state()
            t_start = time.monotonic()
            t_end = t_start + duration
            iter_idx = 0
            
            # Start recording automatically
            env.start_episode(t_start - time.monotonic() + time.time())
            print('Recording started automatically')
            
            try:
                while time.monotonic() < t_end:
                    t_cycle_end = t_start + (iter_idx + 1) * dt
                    t_sample = t_cycle_end - command_latency
                    # 确保target_time在未来（至少比当前时间大一个控制周期）
                    # 使用2*dt而不是1*dt作为安全边界，避免时间戳断言错误
                    t_command_target = t_cycle_end + 2 * dt

                    # Get observations
                    obs = env.get_obs()

                    # Get SmallArm command
                    joint_state = sm.get_joint_state()
                    joints = joint_state[:6]
                    gripper_pos = joint_state[6]

                    # Record actions without executing robot movement
                    # This is for data collection only, robot stays stationary
                    target_time = t_command_target - time.monotonic() + time.time()
                    
                    # Record action data manually to action_accumulator
                    if env.action_accumulator is not None:
                        # Compute FK to get TCP pose
                        tcp_pose = ur7e_fk(joints)
                        # Combine with gripper
                        action_7d = np.append(tcp_pose, gripper_pos)
                        env.action_accumulator.put(
                            np.array([action_7d]),
                            np.array([target_time])
                        )
                    if env.stage_accumulator is not None:
                        env.stage_accumulator.put(
                            np.array([0]),
                            np.array([target_time])
                        )
                    
                    # Print status every 10 iterations
                    if iter_idx % 10 == 0:
                        elapsed = time.monotonic() - t_start
                        remaining = duration - elapsed
                        print("Iteration {}, Elapsed: {:.1f}s, Remaining: {:.1f}s".format(
                            iter_idx, elapsed, remaining))
                    
                    precise_wait(t_cycle_end)
                    iter_idx += 1
                    
            except KeyboardInterrupt:
                print("\nInterrupted by user")
            
            # Stop recording
            env.end_episode()
            print('Recording stopped. Total iterations: {}'.format(iter_idx))
            
            episode_id = env.replay_buffer.n_episodes - 1
            print('Episode {} saved to {}'.format(episode_id, output))
            print('Data collection completed successfully!')

if __name__ == '__main__':
    main()
