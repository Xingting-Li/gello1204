#!/usr/bin/env python
# -*- coding: utf-8 -*-

import socket
import struct
import time
import numpy as np


class URDataReader:
    """UR机械臂数据读取类"""
    
    def __init__(self, robot_ip, port=30003):
        """
        初始化UR数据读取器
        
        Args:
            robot_ip (str): UR机械臂的IP地址
            port (int): 实时数据端口，默认30003
        """
        self.robot_ip = robot_ip
        self.port = port
        self.socket = None
        self.connected = False
        
    def connect(self):
        """连接到UR机械臂"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(5)  # 设置5秒超时
            self.socket.connect((self.robot_ip, self.port))
            self.connected = True
            print(f"成功连接到UR机械臂: {self.robot_ip}:{self.port}")
            return True
        except Exception as e:
            print(f"连接失败: {e}")
            self.connected = False
            return False
    
    def disconnect(self):
        """断开连接"""
        if self.socket:
            self.socket.close()
            self.connected = False
            print("已断开连接")
    
    def read_data_packet(self):
        """读取一个完整的数据包"""
        if not self.connected:
            print("未连接到机械臂")
            return None
        
        try:
            # 读取数据包头部，获取数据包大小
            header = self.socket.recv(4)
            if len(header) < 4:
                return None
            
            packet_size = struct.unpack('>I', header)[0]  # 大端序整数
            
            # 读取剩余数据
            remaining_data = packet_size - 4
            data = b''
            while len(data) < remaining_data:
                chunk = self.socket.recv(remaining_data - len(data))
                if not chunk:
                    break
                data += chunk
            
            return header + data
        
        except socket.timeout:
            print("读取数据超时")
            return None
        except Exception as e:
            print(f"读取数据错误: {e}")
            return None
    
    def parse_robot_data(self, data_packet):
        """
        解析UR机械臂数据包
        
        Returns:
            dict: 包含关节电流和力传感器数据的字典
        """
        if not data_packet or len(data_packet) < 1060:
            return None
        
        try:
            # 跳过数据包头部
            offset = 4
            
            # 解析数据包类型
            message_type = struct.unpack('>B', data_packet[offset:offset+1])[0]
            offset += 1
            
            # 跳过时间戳等信息，定位到关节数据
            offset = 252  # 根据UR协议文档调整偏移量
            
            # 读取6个关节的电流数据 (6 * 8 bytes)
            joint_currents = []
            for i in range(6):
                current = struct.unpack('>d', data_packet[offset:offset+8])[0]
                joint_currents.append(current)
                offset += 8
            
            # 跳转到力传感器数据位置
            force_offset = 540  # 力传感器数据在数据包中的位置
            
            # 读取6维力传感器数据 (Fx, Fy, Fz, Mx, My, Mz)
            tcp_force = []
            for i in range(6):
                force = struct.unpack('>d', data_packet[force_offset:force_offset+8])[0]
                tcp_force.append(force)
                force_offset += 8
            
            return {
                'timestamp': time.time(),
                'joint_currents': joint_currents,
                'tcp_force': tcp_force
            }
            
        except Exception as e:
            print(f"数据解析错误: {e}")
            return None
    
    def get_robot_state(self):
        """获取机械臂当前状态"""
        data_packet = self.read_data_packet()
        if data_packet:
            return self.parse_robot_data(data_packet)
        return None
    
    def monitor_continuous(self, duration=10, frequency=10):
        """
        连续监控机械臂状态
        
        Args:
            duration (float): 监控持续时间（秒）
            frequency (int): 监控频率（Hz）
        """
        if not self.connected:
            print("请先连接到机械臂")
            return
        
        print(f"开始监控，持续时间: {duration}秒，频率: {frequency}Hz")
        print("-" * 80)
        print(f"{'时间':>10} | {'关节电流(A)':^42} | {'末端力(N/Nm)':^42}")
        print(f"{'':>10} | {'J1':>6} {'J2':>6} {'J3':>6} {'J4':>6} {'J5':>6} {'J6':>6} | {'Fx':>6} {'Fy':>6} {'Fz':>6} {'Mx':>6} {'My':>6} {'Mz':>6}")
        print("-" * 80)
        
        start_time = time.time()
        interval = 1.0 / frequency
        
        try:
            while time.time() - start_time < duration:
                loop_start = time.time()
                
                robot_data = self.get_robot_state()
                if robot_data:
                    # 显示当前时间
                    current_time = time.strftime("%H:%M:%S", time.localtime())
                    
                    # 格式化关节电流数据
                    currents_str = " ".join([f"{curr:6.3f}" for curr in robot_data['joint_currents']])
                    
                    # 格式化力传感器数据
                    forces_str = " ".join([f"{force:6.1f}" for force in robot_data['tcp_force']])
                    
                    print(f"{current_time:>10} | {currents_str} | {forces_str}")
                
                # 控制循环频率
                elapsed = time.time() - loop_start
                if elapsed < interval:
                    time.sleep(interval - elapsed)
                    
        except KeyboardInterrupt:
            print("\n监控已停止")


def main():
    """主函数"""
    # UR机械臂IP地址
    ROBOT_IP = "192.168.3.4"
    
    # 创建数据读取器
    ur_reader = URDataReader(ROBOT_IP)
    
    try:
        # 连接机械臂
        if ur_reader.connect():
            print("连接成功！")
            
            # 读取一次当前状态
            print("\n=== 当前机械臂状态 ===")
            current_state = ur_reader.get_robot_state()
            if current_state:
                print(f"时间戳: {current_state['timestamp']}")
                print(f"关节电流 (A): {[f'{curr:.3f}' for curr in current_state['joint_currents']]}")
                print(f"末端力 (N/Nm): {[f'{force:.1f}' for force in current_state['tcp_force']]}")
            
            # 询问是否进行连续监控
            response = input("\n是否进行连续监控？(y/n): ").lower()
            if response == 'y' or response == 'yes':
                try:
                    duration = float(input("请输入监控持续时间(秒，默认10): ") or "10")
                    frequency = int(input("请输入监控频率(Hz，默认10): ") or "10")
                    ur_reader.monitor_continuous(duration, frequency)
                except ValueError:
                    print("输入无效，使用默认参数")
                    ur_reader.monitor_continuous()
        
    except Exception as e:
        print(f"程序运行出错: {e}")
    
    finally:
        # 断开连接
        ur_reader.disconnect()


if __name__ == "__main__":
    main()
