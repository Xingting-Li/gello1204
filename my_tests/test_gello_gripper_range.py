#!/usr/bin/env python3
"""
测试GELLO夹爪的原始角度范围
这个脚本会实时显示GELLO夹爪的原始角度值，帮助你找出最大最小值
"""

import time
import numpy as np
import os

def create_gello_agent():
    """创建GELLO代理"""
    try:
        from gello_software.gello.agents.gello_agent import GelloAgent
        
        # 固定使用 USB0 对应的 serial/by-id 路径
        gello_port = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A50285BI-if00-port0"
        
        if not os.path.exists(gello_port):
            print(f"✗ 错误: 端口 {gello_port} 不存在")
            print("提示: 这个路径对应 /dev/ttyUSB0")
            print("请检查:")
            print("  1. GELLO设备是否已连接")
            print("  2. USB线缆是否正常")
            print("  3. 是否有设备权限 (可能需要: sudo chmod 666 /dev/ttyUSB*)")
            return None, None
        
        print(f"正在连接到: {gello_port}")
        
        # 创建 GELLO 代理
        agent = GelloAgent(port=gello_port)
        print(f"✓ 成功连接到GELLO设备")
        
        return agent, gello_port
        
    except ImportError as e:
        print(f"✗ 错误: 无法导入 gello 库")
        print(f"详细错误: {e}")
        return None, None
    except Exception as e:
        print(f"✗ 错误: 无法连接到GELLO设备")
        print(f"详细错误: {e}")
        return None, None

def main():
    print("=" * 80)
    print("GELLO夹爪原始角度范围测试")
    print("=" * 80)
    print("\n正在查找GELLO设备...")
    
    agent, port = create_gello_agent()
    
    if agent is None:
        print("\n✗ 错误：无法创建GELLO代理")
        return
    
    print(f"\n✓ 已连接到: {port}")
    print("\n" + "=" * 80)
    print("测试说明:")
    print("  1. 慢慢移动GELLO的夹爪，从完全关闭到完全打开")
    print("  2. 观察屏幕上显示的原始角度值")
    print("  3. 记录下最小值和最大值")
    print("  4. 按 Ctrl+C 退出程序")
    print("=" * 80)
    print()
    
    # 统计变量
    min_angle = float('inf')
    max_angle = float('-inf')
    history = []
    
    try:
        while True:
            # 读取所有关节状态
            # GelloAgent 使用 act() 方法获取状态
            joint_state = agent.act({})  # 传入空字典作为观测
            
            if joint_state is not None and len(joint_state) >= 7:
                # 第7个值是夹爪 (索引6)
                gripper_angle = joint_state[6]
                
                # 更新统计
                if gripper_angle < min_angle:
                    min_angle = gripper_angle
                if gripper_angle > max_angle:
                    max_angle = gripper_angle
                
                # 保存历史（最近100个值）
                history.append(gripper_angle)
                if len(history) > 100:
                    history.pop(0)
                
                # 计算平均值和标准差
                avg = np.mean(history)
                std = np.std(history)
                
                # 清屏并显示
                print("\033[H\033[J", end="")  # ANSI清屏
                print("=" * 80)
                print("GELLO夹爪原始角度监测")
                print("=" * 80)
                print(f"\n当前角度:  {gripper_angle:8.4f} rad")
                print(f"平均值:    {avg:8.4f} rad  (标准差: {std:.4f})")
                print(f"\n最小值:    {min_angle:8.4f} rad  ← 完全关闭时的值")
                print(f"最大值:    {max_angle:8.4f} rad  ← 完全打开时的值")
                print(f"范围:      {max_angle - min_angle:8.4f} rad")
                
                # 转换为度数显示
                print(f"\n(度数单位)")
                print(f"当前:      {np.degrees(gripper_angle):8.2f}°")
                print(f"最小值:    {np.degrees(min_angle):8.2f}°")
                print(f"最大值:    {np.degrees(max_angle):8.2f}°")
                print(f"范围:      {np.degrees(max_angle - min_angle):8.2f}°")
                
                # 显示进度条
                if max_angle > min_angle:
                    range_val = max_angle - min_angle
                    progress = (gripper_angle - min_angle) / range_val
                    progress = np.clip(progress, 0, 1)
                    bar_len = 50
                    filled = int(bar_len * progress)
                    bar = '█' * filled + '░' * (bar_len - filled)
                    print(f"\n进度: [{bar}] {progress*100:.1f}%")
                
                print("\n" + "=" * 80)
                print("提示:")
                print("  • 慢慢移动夹爪，确保记录到完全关闭和完全打开的值")
                print("  • 按 Ctrl+C 退出并显示配置建议")
                print("=" * 80)
                
            time.sleep(0.1)  # 10Hz 更新频率
            
    except KeyboardInterrupt:
        print("\n\n" + "=" * 80)
        print("测试完成！")
        print("=" * 80)
        
        if min_angle != float('inf') and max_angle != float('-inf'):
            print(f"\n记录到的夹爪原始角度范围:")
            print(f"  最小值 (关闭): {min_angle:.6f} rad  ({np.degrees(min_angle):.2f}°)")
            print(f"  最大值 (打开): {max_angle:.6f} rad  ({np.degrees(max_angle):.2f}°)")
            print(f"  范围:          {max_angle - min_angle:.6f} rad  ({np.degrees(max_angle - min_angle):.2f}°)")
            
            print("\n" + "=" * 80)
            print("建议的配置代码:")
            print("=" * 80)
            print("\n在 small_arm_force.py 中修改归一化公式：")
            print()
            print("# 原来的代码（可能不准确）:")
            print("# gripper_normalized = (raw_gripper + np.pi) / (2 * np.pi)")
            print()
            print("# 新的代码（基于实测值）:")
            print(f"MIN_GRIPPER_ANGLE = {min_angle:.6f}  # 夹爪完全关闭")
            print(f"MAX_GRIPPER_ANGLE = {max_angle:.6f}  # 夹爪完全打开")
            print("gripper_normalized = (raw_gripper - MIN_GRIPPER_ANGLE) / (MAX_GRIPPER_ANGLE - MIN_GRIPPER_ANGLE)")
            print("gripper_normalized = np.clip(gripper_normalized, 0.0, 1.0)")
            print()
            print("=" * 80)
            
            # 也显示一些有用的测试值
            print("\n测试映射结果:")
            test_angles = [min_angle, (min_angle + max_angle) / 2, max_angle]
            test_names = ["关闭", "半开", "打开"]
            for angle, name in zip(test_angles, test_names):
                normalized = (angle - min_angle) / (max_angle - min_angle)
                normalized = np.clip(normalized, 0.0, 1.0)
                gripper_cmd = int(normalized * 1000)
                print(f"  {name:6s}: {angle:.4f} rad → 归一化 {normalized:.4f} → 夹爪指令 {gripper_cmd:4d}")
            
        else:
            print("\n✗ 没有记录到有效数据")
        
        print("\n" + "=" * 80)
    
    finally:
        # GelloAgent 会自动清理资源
        print("\n✓ GELLO设备已断开")

if __name__ == "__main__":
    main()
