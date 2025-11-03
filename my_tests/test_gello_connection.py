#!/usr/bin/env python3
"""
GELLO设备测试脚本
用于验证GELLO设备是否正常工作，无需连接UR机械臂

使用方法:
    python test_gello_connection.py
"""

import glob
import numpy as np
import time

def test_gello_detection():
    """测试GELLO设备是否能被检测到"""
    print("=" * 60)
    print("测试1: GELLO设备检测")
    print("=" * 60)
    
    # 使用 /dev/serial/by-id/* 方式（GELLO需要这种路径）
    usb_ports = sorted(glob.glob("/dev/serial/by-id/usb-FTDI*"))
    print(f"检测到 {len(usb_ports)} 个 GELLO 设备:")
    for i, port in enumerate(usb_ports):
        print(f"  {i+1}. {port}")
        # 显示对应的ttyUSB设备
        import os
        if os.path.islink(port):
            target = os.readlink(port)
            print(f"      -> {target}")
    
    if len(usb_ports) == 0:
        print("\n❌ 错误: 未检测到任何GELLO设备")
        print("   解决方案:")
        print("   1. 检查GELLO设备是否已连接")
        print("   2. 确保有USB访问权限: sudo usermod -a -G dialout $USER")
        print("   3. 重新登录或重启系统使权限生效")
        print("   4. 检查设备: ls -l /dev/serial/by-id/")
        return None
    else:
        print(f"\n✅ 成功检测到 {len(usb_ports)} 个GELLO设备")
        print(f"   将使用: {usb_ports[0]}")
        return usb_ports

def test_gello_initialization(ports):
    """测试GELLO设备初始化"""
    print("\n" + "=" * 60)
    print("测试2: GELLO设备初始化")
    print("=" * 60)
    
    try:
        from gello_software.gello.agents.gello_agent import GelloAgent
        print("✅ 成功导入 GelloAgent")
    except ImportError as e:
        print(f"❌ 错误: 无法导入 GelloAgent: {e}")
        print("   解决方案:")
        print("   1. 安装gello软件: cd gello_software && pip install -e .")
        return None
    
    # 尝试初始化第一个端口
    port = ports[0]
    print(f"\n尝试初始化端口: {port}")
    
    try:
        agent = GelloAgent(port=port)
        print("✅ 成功初始化 GELLO 设备")
        return agent
    except Exception as e:
        print(f"❌ 错误: GELLO初始化失败: {e}")
        print("   可能原因:")
        print("   1. 端口被占用")
        print("   2. 设备通信错误")
        print("   3. GELLO硬件故障")
        return None

def test_gello_reading(agent, num_samples=10):
    """测试GELLO数据读取"""
    print("\n" + "=" * 60)
    print("测试3: GELLO数据读取")
    print("=" * 60)
    print(f"读取 {num_samples} 个样本...")
    print("请移动GELLO设备以观察数值变化")
    print()
    
    try:
        for i in range(num_samples):
            obs = {}
            joint_angles = agent.act(obs)
            
            print(f"样本 {i+1}/{num_samples}:")
            print(f"  关节数量: {len(joint_angles)}")
            
            # 显示前6个关节（UR关节）
            if len(joint_angles) >= 6:
                joints_rad = joint_angles[:6]
                joints_deg = np.degrees(joints_rad)
                print(f"  UR关节角度(弧度): {joints_rad}")
                print(f"  UR关节角度(度):   {joints_deg}")
            
            # 显示夹爪值
            if len(joint_angles) > 6:
                gripper_raw = joint_angles[6]
                # 归一化到[0,1]
                gripper_normalized = (gripper_raw + np.pi) / (2 * np.pi)
                gripper_normalized = np.clip(gripper_normalized, 0.0, 1.0)
                print(f"  夹爪原始值: {gripper_raw:.4f} rad")
                print(f"  夹爪归一化: {gripper_normalized:.4f} (0=打开, 1=闭合)")
            
            print()
            time.sleep(0.5)
        
        print("✅ 数据读取测试完成")
        return True
    except Exception as e:
        print(f"❌ 错误: 数据读取失败: {e}")
        return False

def test_gello_mapping():
    """测试GELLO到UR的坐标映射"""
    print("\n" + "=" * 60)
    print("测试4: GELLO到UR坐标映射")
    print("=" * 60)
    
    # 测试映射参数（来自control_ur_with_gello3.py）
    joint_signs = np.array([1, 1, 1, 1, 1, 1])
    joint_offsets_deg = np.array([-360, -180, -180, -180, -270, 0])
    joint_offsets_rad = np.radians(joint_offsets_deg)
    
    print("映射参数:")
    print(f"  关节符号: {joint_signs}")
    print(f"  关节偏移(度): {joint_offsets_deg}")
    print(f"  关节偏移(弧度): {joint_offsets_rad}")
    print()
    
    # 测试几个典型值
    test_cases = [
        ("零位", np.zeros(6)),
        ("示例1", np.radians([0, -90, -90, -90, 90, 0])),
        ("示例2", np.radians([45, -45, -90, -135, 45, 90])),
    ]
    
    print("映射测试:")
    for name, gello_joints_rad in test_cases:
        ur_joints_rad = gello_joints_rad * joint_signs + joint_offsets_rad
        ur_joints_deg = np.degrees(ur_joints_rad)
        gello_joints_deg = np.degrees(gello_joints_rad)
        
        print(f"\n  {name}:")
        print(f"    GELLO(度): {gello_joints_deg}")
        print(f"    UR(度):    {ur_joints_deg}")
    
    print("\n✅ 映射测试完成")

def main():
    print("\n" + "=" * 60)
    print("GELLO设备测试程序")
    print("=" * 60)
    print()
    
    # 测试1: 设备检测
    ports = test_gello_detection()
    if ports is None:
        return
    
    # 测试2: 设备初始化
    agent = test_gello_initialization(ports)
    if agent is None:
        return
    
    # 测试3: 数据读取
    success = test_gello_reading(agent, num_samples=10)
    if not success:
        return
    
    # 测试4: 坐标映射
    test_gello_mapping()
    
    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)
    print("\n如果所有测试都通过，你可以运行主程序:")
    print("  python my_real_robot_force.py -o <输出目录> -ri <UR_IP>")
    print()

if __name__ == "__main__":
    main()
