#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UR5E机械臂数据读取 - 使用RTDE版本 (高级版)
RTDE (Real-Time Data Exchange) 是UR官方推荐的实时数据接口

需要先安装: pip install ur-rtde numpy
"""
import rtde_receive
try:
    import rtde_receive
    RTDE_AVAILABLE = True
except ImportError:
    RTDE_AVAILABLE = False

import time
import numpy as np


class UR5EMonitor:
    """UR5E RTDE监控类"""
    
    def __init__(self, robot_ip, frequency=125.0):
        """
        初始化RTDE监控器
        
        Args:
            robot_ip (str): 机械臂IP地址  
            frequency (float): RTDE频率，默认125Hz
        """
        self.robot_ip = robot_ip
        self.frequency = frequency
        self.rtde_r = None
        self.connected = False
    
    def connect(self):
        """连接机械臂"""
        if not RTDE_AVAILABLE:
            print("错误: ur-rtde库未安装")
            print("请运行: pip install ur-rtde")
            return False
        
        try:
            print(f"正在连接到UR5E: {self.robot_ip}...")
            self.rtde_r = rtde_receive.RTDEReceiveInterface(
                self.robot_ip, 
                frequency=self.frequency
            )
            
            if self.rtde_r.isConnected():
                self.connected = True
                print(f"✓ 成功连接到UR5E: {self.robot_ip}")
                print(f"✓ RTDE频率: {self.frequency}Hz")
                return True
            else:
                print("✗ RTDE连接失败")
                return False
                
        except Exception as e:
            print(f"连接失败: {e}")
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
    
    def get_joint_currents(self):
        """获取关节电流"""
        if not self.connected or self.rtde_r is None:
            return None
        try:
            return self.rtde_r.getActualCurrent()
        except:
            return None
    
    def get_tcp_force(self):
        """获取TCP力传感器数据"""
        if not self.connected or self.rtde_r is None:
            return None
        try:
            if hasattr(self.rtde_r, "getActualTCPForce"):
                return self.rtde_r.getActualTCPForce()
            else:
                print("错误: RTDE接口不支持 getActualTCPForce 方法")
                return None
        except Exception as e:
            print(f"获取TCP力数据失败: {e}")
            return None
    
    def get_all_data(self):
        """获取所有相关数据"""
        if not self.connected:
            return None
        
        try:
            data = {
                'joint_currents': self.rtde_r.getActualCurrent(),
                'tcp_force': self.rtde_r.getActualTCPForce(),
                'joint_positions': self.rtde_r.getActualQ(),
                'joint_velocities': self.rtde_r.getActualQd(),
                'tcp_pose': self.rtde_r.getActualTCPPose(),
                'joint_temperatures': self.rtde_r.getJointTemperatures(),
                'robot_mode': self.rtde_r.getRobotMode(),
                'timestamp': self.rtde_r.getTimestamp()
            }
            return data
        except Exception as e:
            print(f"数据读取错误: {e}")
            return None
    
    def monitor_data(self, duration=30, frequency=10):
        """监控数据"""
        if not self.connected:
            print("请先连接机械臂")
            return
        
        print(f"开始监控 - 持续{duration}秒，显示频率{frequency}Hz")
        print("按 Ctrl+C 可提前停止")
        print("=" * 90)
        print(f"{'时间':<10} | {'关节电流(A)':<42} | {'TCP力(N/Nm)':<30}")
        print("=" * 90)
        
        start_time = time.time()
        interval = 1.0 / frequency
        
        try:
            while time.time() - start_time < duration:
                loop_start = time.time()
                
                # 获取数据
                currents = self.get_joint_currents()
                forces = self.get_tcp_force()
                
                if currents is not None and forces is not None:
                    timestamp = time.strftime("%H:%M:%S")
                    
                    # 格式化关节电流
                    current_str = " ".join([f"{c:6.3f}" for c in currents])
                    
                    # 格式化力数据（分别显示力和力矩）
                    force_str = " ".join([f"{f:6.1f}" for f in forces[:3]])  # Fx,Fy,Fz
                    torque_str = " ".join([f"{t:5.2f}" for t in forces[3:]])  # Mx,My,Mz
                    
                    print(f"{timestamp:<10} | {current_str} | {force_str} | {torque_str}")
                
                # 控制频率
                elapsed = time.time() - loop_start
                sleep_time = max(0, interval - elapsed)
                time.sleep(sleep_time)
                
        except KeyboardInterrupt:
            print("\n监控已停止")


def main_rtde():
    """使用RTDE的主函数"""
    robot_ip = "192.168.3.4"
    
    monitor = UR5EMonitor(robot_ip, frequency=500.0)
    
    try:
        if monitor.connect():
            # 显示一次当前状态
            print("\n=== 当前状态 ===")
            data = monitor.get_all_data()
            
            if data:
                print(f"关节电流: {[f'{c:.3f}A' for c in data['joint_currents']]}")
                print(f"TCP力: {[f'{f:.1f}' for f in data['tcp_force'][:3]]}N")
                print(f"TCP力矩: {[f'{t:.2f}' for t in data['tcp_force'][3:]]}Nm")
                print(f"关节温度: {[f'{t:.1f}°C' for t in data['joint_temperatures']]}")
                
                # 机器人模式
                robot_modes = {
                    -1: "NO_CONTROLLER", 0: "DISCONNECTED", 1: "CONFIRM_SAFETY", 
                    2: "BOOTING", 3: "POWER_OFF", 4: "POWER_ON", 
                    5: "IDLE", 6: "BACKDRIVE", 7: "RUNNING", 8: "UPDATING_FIRMWARE"
                }
                print(f"机器人模式: {robot_modes.get(data['robot_mode'], '未知')}")
            
            # 询问是否连续监控
            print("\n请选择操作:")
            print("1. 连续监控（固定时长）")
            print("2. 退出")
            
            choice = input("请选择 (1-2): ").strip()
            
            if choice == '1':
                try:
                    duration = float(input("监控时长(秒，默认60): ") or "60")
                    frequency = int(input("显示频率(Hz，默认10): ") or "10")
                    monitor.monitor_data(duration, frequency)
                except ValueError:
                    print("输入无效，使用默认参数")
                    monitor.monitor_data()
    
    except Exception as e:
        print(f"程序出错: {e}")
    
    finally:
        monitor.disconnect()


if __name__ == "__main__":
    if RTDE_AVAILABLE:
        main_rtde()
    else:
        print("ur-rtde库未安装，无法使用此版本")
        print("请运行以下命令安装:")
        print("pip install ur-rtde numpy")
        print("\n或者使用 ur_simple.py 中的基础版本")