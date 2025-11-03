#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GELLO 设备诊断脚本
用于诊断和修复 GELLO 设备连接问题
"""

import os
import subprocess
import time
import glob
import sys
import stat
from pathlib import Path

def check_port_permissions(port):
    """检查端口权限"""
    print(f"\n=== 检查端口权限 ===")
    try:
        port_stat = os.stat(port)
        port_mode = stat.filemode(port_stat.st_mode)
        print(f"端口: {port}")
        print(f"权限: {port_mode}")
        print(f"所有者: uid={port_stat.st_uid}")
        print(f"组: gid={port_stat.st_gid}")
        
        # 检查当前用户是否在 dialout 组
        try:
            result = subprocess.run(['groups'], capture_output=True, text=True)
            groups = result.stdout.strip()
            print(f"当前用户组: {groups}")
            
            if 'dialout' not in groups:
                print("⚠️  当前用户不在 dialout 组中！")
                print("解决方法：运行以下命令后重新登录：")
                print(f"sudo usermod -a -G dialout $USER")
                return False
            else:
                print("✓ 用户在 dialout 组中")
                
        except Exception as e:
            print(f"检查用户组失败: {e}")
            
        # 检查端口是否可读写
        if os.access(port, os.R_OK | os.W_OK):
            print("✓ 端口可读写")
            return True
        else:
            print("❌ 端口不可读写")
            return False
            
    except FileNotFoundError:
        print(f"❌ 端口 {port} 不存在")
        return False
    except Exception as e:
        print(f"检查端口权限失败: {e}")
        return False

def check_processes_using_port(port):
    """检查是否有其他进程在使用端口"""
    print(f"\n=== 检查端口占用情况 ===")
    try:
        # 使用 lsof 检查端口占用
        result = subprocess.run(['lsof', port], capture_output=True, text=True)
        if result.returncode == 0:
            print("❌ 端口被以下进程占用：")
            print(result.stdout)
            
            # 尝试杀死占用进程
            lines = result.stdout.strip().split('\n')[1:]  # 跳过标题行
            for line in lines:
                parts = line.split()
                if len(parts) >= 2:
                    pid = parts[1]
                    print(f"尝试杀死进程 PID: {pid}")
                    try:
                        subprocess.run(['kill', '-9', pid], check=True)
                        print(f"✓ 成功杀死进程 {pid}")
                    except subprocess.CalledProcessError:
                        print(f"❌ 无法杀死进程 {pid}，可能需要 sudo 权限")
            return False
        else:
            print("✓ 端口未被其他进程占用")
            return True
            
    except FileNotFoundError:
        print("lsof 命令未找到，无法检查端口占用")
        return True
    except Exception as e:
        print(f"检查端口占用失败: {e}")
        return True

def test_port_basic_access(port):
    """测试端口基本访问"""
    print(f"\n=== 测试端口基本访问 ===")
    try:
        # 尝试打开端口
        import serial
        ser = serial.Serial(port, 57600, timeout=1)
        ser.close()
        print("✓ 端口可以正常打开和关闭")
        return True
    except ImportError:
        print("❌ pyserial 未安装，无法测试端口访问")
        return False
    except Exception as e:
        print(f"❌ 端口访问测试失败: {e}")
        return False

def scan_dynamixel_servos(port):
    """扫描 Dynamixel 舵机"""
    print(f"\n=== 扫描 Dynamixel 舵机 ===")
    
    try:
        from dynamixel_sdk import PortHandler, PacketHandler
        from dynamixel_sdk.robotis_def import COMM_SUCCESS
        
        # 尝试不同的波特率
        baudrates = [57600, 115200, 1000000, 2000000]
        
        for baudrate in baudrates:
            print(f"\n尝试波特率: {baudrate}")
            
            portHandler = PortHandler(port)
            packetHandler = PacketHandler(2.0)
            
            if not portHandler.openPort():
                print(f"❌ 无法打开端口 {port}")
                continue
                
            if not portHandler.setBaudRate(baudrate):
                print(f"❌ 无法设置波特率 {baudrate}")
                portHandler.closePort()
                continue
            
            print(f"✓ 成功连接，波特率: {baudrate}")
            
            # 扫描 ID 1-10 的舵机
            found_servos = []
            for servo_id in range(1, 11):
                # 尝试读取模型号
                model_number, dxl_comm_result, dxl_error = packetHandler.read2ByteTxRx(
                    portHandler, servo_id, 0  # 地址 0 是模型号
                )
                
                if dxl_comm_result == COMM_SUCCESS and dxl_error == 0:
                    print(f"✓ 发现舵机 ID {servo_id}, 模型号: {model_number}")
                    found_servos.append((servo_id, model_number))
                elif servo_id <= 3:  # 只显示前几个ID的详细错误信息
                    print(f"  ID {servo_id}: comm_result={dxl_comm_result}, error={dxl_error}")
            
            portHandler.closePort()
            
            if found_servos:
                print(f"✓ 在波特率 {baudrate} 下发现 {len(found_servos)} 个舵机")
                return baudrate, found_servos
            else:
                print(f"  在波特率 {baudrate} 下未发现舵机")
                
        print("❌ 在所有波特率下都未发现舵机")
        return None, []
        
    except ImportError as e:
        print(f"❌ 导入 dynamixel_sdk 失败: {e}")
        return None, []
    except Exception as e:
        print(f"❌ 扫描舵机失败: {e}")
        return None, []

def fix_permissions():
    """修复权限问题"""
    print(f"\n=== 尝试修复权限问题 ===")
    
    # 检查是否有 sudo 权限
    try:
        result = subprocess.run(['sudo', '-n', 'true'], capture_output=True)
        if result.returncode != 0:
            print("需要 sudo 权限来修复权限问题")
            print("请运行：sudo usermod -a -G dialout $USER")
            print("然后重新登录系统")
            return False
    except Exception:
        print("无法检查 sudo 权限")
        return False
    
    try:
        # 将用户添加到 dialout 组
        username = os.getenv('USER')
        if username is None:
            print("❌ 无法获取用户名")
            return False
        subprocess.run(['sudo', 'usermod', '-a', '-G', 'dialout', username], check=True)
        print(f"✓ 已将用户 {username} 添加到 dialout 组")
        print("请重新登录系统使更改生效")
        
        # 设置 udev 规则
        udev_rule = '''
# FTDI devices
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6001", MODE="0666"
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6014", MODE="0666"
# Generic USB serial devices
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", MODE="0666"
'''
        
        with open('/tmp/99-gello.rules', 'w') as f:
            f.write(udev_rule)
            
        subprocess.run(['sudo', 'cp', '/tmp/99-gello.rules', '/etc/udev/rules.d/'], check=True)
        subprocess.run(['sudo', 'udevadm', 'control', '--reload-rules'], check=True)
        subprocess.run(['sudo', 'udevadm', 'trigger'], check=True)
        
        print("✓ 已设置 udev 规则")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ 修复权限失败: {e}")
        return False
    except Exception as e:
        print(f"❌ 修复权限失败: {e}")
        return False

def main():
    print("GELLO 设备诊断脚本")
    print("=" * 50)
    
    # 1. 查找可用端口
    print("\n=== 查找可用端口 ===")
    usb_ports = glob.glob("/dev/serial/by-id/*")
    tty_ports = glob.glob("/dev/ttyUSB*")
    
    all_ports = usb_ports + tty_ports
    print(f"发现端口: {all_ports}")
    
    if not all_ports:
        print("❌ 未发现任何端口")
        print("\n可能的解决方法：")
        print("1. 检查 GELLO 设备是否已连接")
        print("2. 检查 USB 线缆是否正常")
        print("3. 运行 'dmesg | tail' 查看系统消息")
        return
    
    # 选择端口进行诊断
    if len(usb_ports) > 0:
        target_port = usb_ports[0]
        print(f"使用端口: {target_port}")
    else:
        target_port = tty_ports[0]
        print(f"使用端口: {target_port}")
    
    # 2. 检查权限
    permissions_ok = check_port_permissions(target_port)
    
    # 3. 检查端口占用
    port_free = check_processes_using_port(target_port)
    
    # 4. 测试基本访问
    basic_access_ok = test_port_basic_access(target_port)
    
    # 5. 扫描舵机
    if permissions_ok and port_free and basic_access_ok:
        working_baudrate, servos = scan_dynamixel_servos(target_port)
        
        if working_baudrate and servos:
            print(f"\n✓ 诊断完成：在波特率 {working_baudrate} 下发现 {len(servos)} 个舵机")
            print("建议的解决方案：")
            print(f"1. 使用端口: {target_port}")
            print(f"2. 使用波特率: {working_baudrate}")
            print(f"3. 舵机列表: {[servo[0] for servo in servos]}")
        else:
            print("\n❌ 未发现任何舵机")
            print("可能的问题：")
            print("1. 舵机未正确连接")
            print("2. 舵机损坏")
            print("3. 波特率配置错误")
            print("4. 需要先给舵机供电")
    else:
        print("\n❌ 基础连接有问题，请先解决权限和端口占用问题")
        
        if not permissions_ok:
            print("\n尝试修复权限问题？(y/n): ", end="")
            if input().lower() == 'y':
                fix_permissions()

if __name__ == "__main__":
    main()