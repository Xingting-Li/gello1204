#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UR5E机械臂数据读取 - 使用RTDE版本
RTDE (Real-Time Data Exchange) 是UR官方推荐的实时数据接口

需要安装: pip install ur-rtde numpy
"""

import rtde_receive
import time
import numpy as np
import sys


class UR5E_RTDE_Monitor:
    """UR5E RTDE数据监控类"""
    
    def __init__(self, robot_ip, frequency=125.0):
        """
        初始化RTDE监控器
        
        Args:
            robot_ip (str): 机械臂IP地址
            frequency (float): RTDE频率，默认125Hz（UR5e支持最高125Hz）
        """
        self.robot_ip = robot_ip
        self.frequency = frequency
        self.rtde_r = None
        self.connected = False
        
        # 定义要读取的RTDE变量
        self.rtde_variables = [
            'actual_current',           # 关节电流
            'actual_TCP_force',         # TCP力传感器
            'actual_q',                 # 关节位置
            'actual_qd',               # 关节速度
            'actual_TCP_pose',         # TCP位姿
            'target_current',          # 目标电流
            'joint_temperatures',      # 关节温度
            'robot_mode',              # 机器人模式
            'safety_mode',             # 安全模式
            'timestamp'                # 时间戳
        ]
    
    def connect(self):
        """连接到UR机械臂"""
        try:
            print(f"正在连接到UR5E: {self.robot_ip}...")
            self.rtde_r = rtde_receive.RTDEReceiveInterface(
                self.robot_ip, 
                frequency=self.frequency
            )
            
            # 检查连接状态
            if self.rtde_r.isConnected():
                self.connected = True
                print(f"✓ 成功连接到UR5E: {self.robot_ip}")
                print(f"✓ RTDE频率: {self.frequency}Hz")
                return True
            else:
                print("✗ RTDE连接失败")
                return False
                
        except Exception as e:
            print(f"✗ 连接错误: {e}")
            return False
    
    def disconnect(self):
        """断开连接"""
        if self.rtde_r:
            try:
                self.rtde_r.disconnect()
                print("已断开RTDE连接")
            except:
                pass
        self.connected = False
    
    def get_robot_data(self):
        """获取机器人实时数据"""
        if not self.connected:
            return None
        
        try:
            data = {}
            
            # 读取关节电流
            data['joint_currents'] = self.rtde_r.getActualCurrent()
            
            # 读取TCP力传感器数据
            data['tcp_force'] = self.rtde_r.getActualTCPForce()
            
            # 读取关节位置
            data['joint_positions'] = self.rtde_r.getActualQ()
            
            # 读取关节速度
            data['joint_velocities'] = self.rtde_r.getActualQd()
            
            # 读取TCP位姿
            data['tcp_pose'] = self.rtde_r.getActualTCPPose()
            
            # 读取目标电流
            data['target_currents'] = self.rtde_r.getTargetCurrent()
            
            # 读取关节温度
            data['joint_temperatures'] = self.rtde_r.getJointTemperatures()
            
            # 读取机器人状态
            data['robot_mode'] = self.rtde_r.getRobotMode()
            data['safety_mode'] = self.rtde_r.getSafetyMode()
            
            # 时间戳
            data['timestamp'] = self.rtde_r.getTimestamp()
            
            return data
            
        except Exception as e:
            print(f"数据读取错误: {e}")
            return None
    
    def print_robot_status(self):
        """打印机器人状态信息"""
        data = self.get_robot_data()
        if not data:
            return
        
        print("\n" + "="*60)
        print("UR5E 机器人状态")
        print("="*60)
        
        # 关节电流
        print("关节电流 (A):")
        for i, current in enumerate(data['joint_currents']):
            print(f"  关节{i+1}: {current:7.3f}A")
        
        # TCP力传感器
        print("\nTCP力传感器 (N/Nm):")
        force_labels = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']
        for i, (label, force) in enumerate(zip(force_labels, data['tcp_force'])):
            unit = "N" if i < 3 else "Nm"
            print(f"  {label}: {force:7.1f}{unit}")
        
        # 关节位置（角度转换为度）
        print("\n关节位置 (度):")
        for i, pos in enumerate(data['joint_positions']):
            print(f"  关节{i+1}: {np.degrees(pos):7.1f}°")
        
        # 关节温度
        print("\n关节温度 (°C):")
        for i, temp in enumerate(data['joint_temperatures']):
            print(f"  关节{i+1}: {temp:5.1f}°C")
        
        # TCP位姿
        print("\nTCP位姿:")
        pose_labels = ['X', 'Y', 'Z', 'Rx', 'Ry', 'Rz']
        for i, (label, pose) in enumerate(zip(pose_labels, data['tcp_pose'])):
            unit = "mm" if i < 3 else "rad"
            value = pose * 1000 if i < 3 else pose  # 位置转换为mm
            print(f"  {label}: {value:8.1f}{unit}")
        
        # 机器人模式
        robot_modes = {
            -1: "ROBOT_MODE_NO_CONTROLLER",
            0: "ROBOT_MODE_DISCONNECTED",
            1: "ROBOT_MODE_CONFIRM_SAFETY",
            2: "ROBOT_MODE_BOOTING",
            3: "ROBOT_MODE_POWER_OFF",
            4: "ROBOT_MODE_POWER_ON",
            5: "ROBOT_MODE_IDLE",
            6: "ROBOT_MODE_BACKDRIVE",
            7: "ROBOT_MODE_RUNNING",
            8: "ROBOT_MODE_UPDATING_FIRMWARE"
        }
        
        print(f"\n机器人模式: {robot_modes.get(data['robot_mode'], '未知')}")
        print(f"安全模式: {data['safety_mode']}")
    
    def monitor_currents_and_forces(self, duration=60, display_frequency=10):
        """
        监控关节电流和力传感器数据
        
        Args:
            duration (float): 监控时长（秒）
            display_frequency (int): 显示频率（Hz）
        """
        if not self.connected:
            print("请先连接机械臂")
            return
        
        print(f"\n开始监控 - 持续{duration}秒，显示频率{display_frequency}Hz")
        print("按 Ctrl+C 可提前停止监控")
        print("=" * 90)
        print(f"{'时间':<10} | {'关节电流(A)':<42} | {'TCP力(N/Nm)':<30}")
        print("=" * 90)
        
        start_time = time.time()
        display_interval = 1.0 / display_frequency
        last_display_time = 0
        
        try:
            while time.time() - start_time < duration:
                current_time = time.time()
                
                # 控制显示频率
                if current_time - last_display_time >= display_interval:
                    data = self.get_robot_data()
                    
                    if data:
                        timestamp = time.strftime("%H:%M:%S", time.localtime())
                        
                        # 格式化关节电流
                        current_str = " ".join([f"{c:6.3f}" for c in data['joint_currents']])
                        
                        # 格式化TCP力（只显示前3个分量）
                        force_str = " ".join([f"{f:6.1f}" for f in data['tcp_force'][:3]])
                        torque_str = " ".join([f"{t:5.2f}" for t in data['tcp_force'][3:]])
                        
                        print(f"{timestamp:<10} | {current_str} | {force_str} | {torque_str}")
                    
                    last_display_time = current_time
                
                time.sleep(0.001)  # 短暂休眠，避免过度占用CPU
                
        except KeyboardInterrupt:
            print("\n\n监控已停止")
    
    def continuous_monitor(self):
        """持续监控模式"""
        if not self.connected:
            print("请先连接机械臂")
            return
        
        print("\n进入持续监控模式")
        print("按 Ctrl+C 停止监控\n")
        
        try:
            while True:
                data = self.get_robot_data()
                if data:
                    # 清屏（Windows）
                    import os
                    os.system('cls' if os.name == 'nt' else 'clear')
                    
                    # 显示实时数据
                    print(f"UR5E实时数据 - {time.strftime('%Y-%m-%d %H:%M:%S')}")
                    print("=" * 60)
                    
                    # 关节电流
                    print("关节电流:")
                    currents_display = " | ".join([f"J{i+1}:{c:6.3f}A" for i, c in enumerate(data['joint_currents'])])
                    print(f"  {currents_display}")
                    
                    # TCP力
                    print("\nTCP力传感器:")
                    force_display = " | ".join([f"{label}:{val:6.1f}" for label, val in zip(['Fx','Fy','Fz'], data['tcp_force'][:3])])
                    torque_display = " | ".join([f"{label}:{val:5.2f}" for label, val in zip(['Mx','My','Mz'], data['tcp_force'][3:])])
                    print(f"  力(N): {force_display}")
                    print(f"  力矩(Nm): {torque_display}")
                    
                    print(f"\n刷新频率: {self.frequency}Hz | 按Ctrl+C停止")
                
                time.sleep(0.1)  # 10Hz显示频率
                
        except KeyboardInterrupt:
            print("\n\n监控已停止")


def main():
    """主函数"""
    robot_ip = "192.168.3.4"
    
    # 创建RTDE监控器
    monitor = UR5E_RTDE_Monitor(robot_ip, frequency=125.0)
    
    try:
        # 连接机械臂
        if not monitor.connect():
            print("连接失败，程序退出")
            return
        
        print("\n请选择操作模式:")
        print("1. 显示当前状态")
        print("2. 监控电流和力传感器（固定时长）")
        print("3. 持续监控模式")
        print("4. 退出")
        
        while True:
            try:
                choice = input("\n请输入选择 (1-4): ").strip()
                
                if choice == '1':
                    monitor.print_robot_status()
                    
                elif choice == '2':
                    try:
                        duration = float(input("监控时长（秒，默认60）: ") or "60")
                        frequency = int(input("显示频率（Hz，默认10）: ") or "10")
                        monitor.monitor_currents_and_forces(duration, frequency)
                    except ValueError:
                        print("输入无效，使用默认参数")
                        monitor.monitor_currents_and_forces()
                        
                elif choice == '3':
                    monitor.continuous_monitor()
                    
                elif choice == '4':
                    break
                    
                else:
                    print("无效选择，请重新输入")
                    
            except KeyboardInterrupt:
                print("\n程序被中断")
                break
    
    except Exception as e:
        print(f"程序运行错误: {e}")
    
    finally:
        monitor.disconnect()
        print("程序结束")


if __name__ == "__main__":
    main()