#!/usr/bin/env python3
"""
使用ttyUSB端口的GELLO控制UR机械臂启动脚本
适用于GELLO在/dev/ttyUSB0，夹爪在/dev/ttyUSB1的情况

使用方法:
    python start_gello_ttyusb.py -o <输出目录> -ri <UR机械臂IP>
    
示例:
    python start_gello_ttyusb.py -o ./demo_data -ri 192.168.1.100
"""

import os
import sys
import click
import glob

# 检查设备是否存在
def check_devices():
    """检查GELLO设备是否连接"""
    ttyusb0 = os.path.exists("/dev/ttyUSB0")
    ttyusb1 = os.path.exists("/dev/ttyUSB1")
    
    print("=" * 60)
    print("设备检查:")
    print("=" * 60)
    
    if ttyusb0:
        print("✅ /dev/ttyUSB0 (GELLO控制) - 已连接")
    else:
        print("❌ /dev/ttyUSB0 (GELLO控制) - 未找到")
    
    if ttyusb1:
        print("✅ /dev/ttyUSB1 (GELLO夹爪) - 已连接")
    else:
        print("❌ /dev/ttyUSB1 (GELLO夹爪) - 未找到")
    
    print()
    
    if not ttyusb0 and not ttyusb1:
        print("错误: 未检测到任何GELLO设备")
        print("请检查:")
        print("  1. USB连接是否正常")
        print("  2. 运行 'ls /dev/ttyUSB*' 查看实际设备")
        print("  3. 确保有权限: sudo usermod -a -G dialout $USER")
        return False
    
    if not ttyusb0:
        print("警告: /dev/ttyUSB0 未找到，GELLO控制可能无法工作")
    
    if not ttyusb1:
        print("警告: /dev/ttyUSB1 未找到，夹爪控制可能无法工作")
    
    return ttyusb0  # 至少需要控制设备

@click.command()
@click.option('--output', '-o', required=True, help="演示数据保存目录")
@click.option('--robot_ip', '-ri', required=True, help="UR机械臂IP地址")
@click.option('--frequency', '-f', default=10, type=float, help="控制频率(Hz)")
@click.option('--gello_port', default="/dev/ttyUSB0", help="GELLO控制端口")
@click.option('--gripper_port', default="/dev/ttyUSB1", help="GELLO夹爪端口")
def main(output, robot_ip, frequency, gello_port, gripper_port):
    """
    使用指定ttyUSB端口启动GELLO控制系统
    """
    print("\n" + "=" * 60)
    print("GELLO控制UR机械臂 - ttyUSB模式")
    print("=" * 60)
    print()
    
    # 检查设备
    if not check_devices():
        print("\n请先连接GELLO设备！")
        return 1
    
    print("=" * 60)
    print("配置信息:")
    print("=" * 60)
    print(f"  GELLO控制端口: {gello_port}")
    print(f"  GELLO夹爪端口: {gripper_port}")
    print(f"  UR机械臂IP:    {robot_ip}")
    print(f"  输出目录:      {output}")
    print(f"  控制频率:      {frequency}Hz")
    print()
    
    # 导入必要的库
    print("正在导入库...")
    try:
        import time
        import queue
        from multiprocessing.managers import SharedMemoryManager
        import multiprocessing as mp
        import cv2
        import numpy as np
        
        from diffusion_policy.real_world.my_real_env_force import RealEnv
        from diffusion_policy.real_world.small_arm_force import SmallArm
        from diffusion_policy.common.precise_sleep import precise_wait
        from diffusion_policy.real_world.keystroke_counter import (
            KeystrokeCounter, Key, KeyCode
        )
        
        print("✅ 库导入成功")
    except ImportError as e:
        print(f"❌ 错误: 库导入失败: {e}")
        return 1
    
    # 设置OpenCV
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    cv2.setNumThreads(1)
    
    # 创建队列和事件
    current_feedback_queue = queue.Queue(maxsize=100)
    start_control_event = mp.Event()
    
    dt = 1/frequency
    
    print("\n正在启动系统...")
    print("=" * 60)
    print()
    
    with SharedMemoryManager() as shm_manager:
        with KeystrokeCounter() as key_counter, \
            SmallArm(
                shm_manager=shm_manager,
                current_feedback_queue=current_feedback_queue,
                use_gello=True,
                gello_port=gello_port,  # 明确指定控制端口
                use_rtde=True,
                ur_ip=robot_ip,
                rtde_control_mode=False,
                start_control_event=start_control_event,
                frequency=frequency
            ) as sm, \
            RealEnv(
                output_dir=output,
                robot_ip=robot_ip,
                obs_image_resolution=(640,480),
                frequency=frequency,
                init_joints=True,
                enable_multi_cam_vis=True,
                record_raw_video=True,
                thread_per_video=3,
                video_crf=21,
                shm_manager=shm_manager,
                camera_serial_numbers=['134722070414', '215222077435'],
                tcp_force_log_dir=output,
                tcp_force_log_frequency=60,
                current_feedback_queue=current_feedback_queue
            ) as env:
            
            # 设置相机曝光
            env.realsense.set_exposure(exposure=250, gain=30)
            env.realsense.set_white_balance(white_balance=5900)
            
            time.sleep(1.0)
            print('Ready!')
            print('=' * 60)
            print('控制说明:')
            print('  键盘 "1" - 开始GELLO控制UR机械臂')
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
            gello_control_started = False
            
            while not stop:
                t_cycle_end = t_start + (iter_idx + 1) * dt
                t_sample = t_cycle_end - 0.01  # command_latency
                t_command_target = t_cycle_end + 2 * dt
                
                obs = env.get_obs()
                
                # 处理按键
                press_events = key_counter.get_press_events()
                for key_stroke in press_events:
                    if key_stroke == KeyCode(char='q'):
                        stop = True
                    elif key_stroke == KeyCode(char='1'):
                        if not gello_control_started:
                            print('\n' + '='*60)
                            print('启动GELLO控制模式...')
                            print('='*60)
                            start_control_event.set()
                            gello_control_started = True
                            time.sleep(0.5)
                        else:
                            print('GELLO控制已经启动!')
                    elif key_stroke == KeyCode(char='c'):
                        env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                        key_counter.clear()
                        is_recording = True
                        print('Recording!')
                    elif key_stroke == KeyCode(char='s'):
                        env.end_episode()
                        key_counter.clear()
                        is_recording = False
                        print('Stopped.')
                    elif key_stroke == Key.backspace:
                        if click.confirm('Are you sure to drop an episode?'):
                            env.drop_episode()
                            key_counter.clear()
                            is_recording = False
                
                stage = key_counter[Key.space]
                
                precise_wait(t_sample)
                
                # 获取GELLO数据
                joint_state = sm.get_joint_state()
                joints = joint_state[:6]
                gripper_pos = joint_state[6]
                
                # 打印调试信息
                if iter_idx % (int(frequency) // 2) == 0:
                    print('\n' + '-'*80)
                    print(f'[调试] 迭代: {iter_idx}, 时间: {time.strftime("%H:%M:%S")}')
                    print(f'[GELLO控制] {"已启动" if gello_control_started else "未启动（按1开始）"}')
                    print(f'[录制状态] {"录制中" if is_recording else "未录制"}')
                    print(f'[Stage] {stage}')
                    print(f'[关节角度(度)]:')
                    joints_deg = np.degrees(joints)
                    for i, angle in enumerate(joints_deg):
                        print(f'  关节{i}: {angle:7.2f}°')
                    print(f'[夹爪位置]: {gripper_pos:.4f}')
                    
                    joint_currents, current_timestamp = sm.get_latest_joint_currents()
                    if joint_currents is not None:
                        print(f'[关节电流(A)]:')
                        for i, current in enumerate(joint_currents):
                            print(f'  关节{i}: {current:6.3f}A')
                        if current_timestamp is not None:
                            latency = time.time() - current_timestamp
                            print(f'[电流延迟]: {latency*1000:.1f}ms')
                    print('-'*80)
                
                # 执行控制
                env.exec_joint_actions(
                    joints=np.array([joints]),
                    timestamps=np.array([t_command_target-time.monotonic()+time.time()]),
                    stages=np.array([stage]),
                    gripper=np.array([gripper_pos])
                )
                
                precise_wait(t_cycle_end)
                iter_idx += 1

if __name__ == '__main__':
    main()
