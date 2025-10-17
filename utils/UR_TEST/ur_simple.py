#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UR5E机械臂数据读取 - 简化版本
读取关节电流和末端力传感器信息
"""

import socket
import struct
import time


def connect_ur_robot(ip, port=30003):
    """连接到UR机械臂"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5)
        sock.connect((ip, port))
        print(f"已连接到UR机械臂: {ip}")
        return sock
    except Exception as e:
        print(f"连接失败: {e}")
        return None


def read_ur_data(sock):
    """读取UR机械臂数据"""
    try:
        # 读取数据包
        data = sock.recv(1060)  # UR实时数据包大小
        
        if len(data) >= 1060:
            # 解析关节电流 (偏移量252, 6个关节 * 8字节)
            joint_currents = []
            offset = 252
            for i in range(6):
                current = struct.unpack('>d', data[offset:offset+8])[0]
                joint_currents.append(current)
                offset += 8
            
            # 解析TCP力传感器数据 (偏移量540, 6个分量 * 8字节)
            tcp_forces = []
            offset = 540
            for i in range(6):
                force = struct.unpack('>d', data[offset:offset+8])[0]
                tcp_forces.append(force)
                offset += 8
            
            return joint_currents, tcp_forces
        
    except Exception as e:
        print(f"读取数据错误: {e}")
        return None, None
    
    return None, None


def main_simple():
    """简化版主函数"""
    robot_ip = "192.168.3.4"
    
    # 连接机械臂
    socket_conn = connect_ur_robot(robot_ip)
    if not socket_conn:
        return
    
    try:
        print("开始读取数据...(按Ctrl+C停止)")
        print("-" * 60)
        print(f"{'时间':<10} | {'关节电流(A)':<30} | {'末端力(N/Nm)'}")
        print("-" * 60)
        
        while True:
            currents, forces = read_ur_data(socket_conn)
            
            if currents and forces:
                timestamp = time.strftime("%H:%M:%S")
                
                # 格式化输出
                current_str = " ".join([f"{c:6.3f}" for c in currents])
                force_str = " ".join([f"{f:6.1f}" for f in forces[:3]])  # 只显示Fx,Fy,Fz
                
                print(f"{timestamp:<10} | {current_str} | {force_str}")
            
            time.sleep(0.1)  # 10Hz频率
            
    except KeyboardInterrupt:
        print("\n停止监控")
    finally:
        socket_conn.close()
        print("连接已关闭")


if __name__ == "__main__":
    main_simple()