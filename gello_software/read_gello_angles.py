#!/usr/bin/env python3
"""
简单的 GELLO 关节角度读取脚本
只读取 GELLO 设备的关节角度，不连接机械臂
"""

import time
import numpy as np
from gello.agents.gello_agent import GelloAgent

def main():
    print("初始化 GELLO 设备...")
    
    # 直接使用 ttyUSB0 端口
    gello_port = "/dev/ttyUSB0"
    print(f"使用端口: {gello_port}")
    
    try:
        # 初始化 GELLO 代理
        gello_agent = GelloAgent(port=gello_port)
        print("GELLO 设备初始化成功！")
        
        print("\n开始读取关节角度 (按 Ctrl+C 停止):")
        print("关节编号:    1      2      3      4      5      6    夹爪")
        print("-" * 65)
        
        # 打印调试信息
        print(f"GELLO 关节ID: {gello_agent._robot._joint_ids}")
        if hasattr(gello_agent._robot, 'gripper_open_close') and gello_agent._robot.gripper_open_close is not None:
            print(f"夹爪配置: 开启位置={np.degrees(gello_agent._robot.gripper_open_close[0]):.1f}°, 关闭位置={np.degrees(gello_agent._robot.gripper_open_close[1]):.1f}°")
        else:
            print("无夹爪配置")
        print("-" * 65)
        
        while True:
            # 获取当前关节状态
            obs = {}  # 空观测，因为我们只需要读取 GELLO
            joint_angles = gello_agent.act(obs)
            
            print(f"\n原始数据长度: {len(joint_angles)}")
            print(f"原始弧度值: {joint_angles}")
            
            # 分别处理关节和夹爪
            if len(joint_angles) > 6:
                # 前6个是关节角度，最后一个是夹爪
                joint_deg = np.degrees(joint_angles[:-1])
                gripper_val = joint_angles[-1]  # 夹爪值已经在0-1范围内
                
                # 打印关节角度
                joints_str = "  ".join([f"{angle:6.1f}" for angle in joint_deg])
                print(f"关节角度(度): {joints_str}  夹爪: {gripper_val:6.3f}")
                print(f"关节ID对应: {gello_agent._robot._joint_ids[:-1]}  夹爪ID: {gello_agent._robot._joint_ids[-1]}")
            else:
                # 只有关节角度，没有夹爪
                joint_deg = np.degrees(joint_angles)
                joints_str = "  ".join([f"{angle:6.1f}" for angle in joint_deg])
                print(f"关节角度(度): {joints_str}  夹爪: 未配置")
                print(f"关节ID对应: {gello_agent._robot._joint_ids}")
            
            time.sleep(0.5)  # 降低更新频率以便查看调试信息
            
    except KeyboardInterrupt:
        print("\n\n程序已停止")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()