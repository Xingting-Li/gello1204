#!/usr/bin/env python3
"""
测试 GELLO 到 UR 的角度转换
不连接机械臂，只显示转换结果
"""

import time
import numpy as np
from gello.agents.gello_agent import GelloAgent

class GelloToURConverter:
    def __init__(self):
        """初始化角度转换器"""
        # GELLO 到 UR 的符号映射（不使用偏移）
        # 根据: GELLO=[1.7, 89.3, 100.1, 79.7, -93.3, -2.8]° 对应 UR=[0, -90, -90, -90, 90, 0]°
        self.joint_signs = np.array([1, -1, -1, -1, -1, 1])  # 符号转换（第5关节为负号）
        
    def convert_gello_to_ur(self, gello_angles: np.ndarray) -> np.ndarray:
        """
        将 GELLO 角度转换为 UR 角度
        
        Args:
            gello_angles: GELLO 的6个关节角度（弧度）
            
        Returns:
            转换后的 UR 角度（弧度）
        """
        ur_angles = gello_angles * self.joint_signs
        return ur_angles

def main():
    print("GELLO 到 UR 角度转换测试")
    print("=" * 80)
    
    # 自动检测 GELLO 端口
    import glob
    usb_ports = glob.glob("/dev/serial/by-id/*")
    
    if len(usb_ports) == 0:
        print("错误: 未找到 GELLO 设备端口")
        return
    
    gello_port = usb_ports[0]
    print(f"使用端口: {gello_port}\n")
    
    try:
        # 初始化 GELLO
        print("正在初始化 GELLO 设备...")
        gello_agent = GelloAgent(port=gello_port)
        print("GELLO 设备初始化成功！\n")
        
        # 创建转换器
        converter = GelloToURConverter()
        
        print("开始读取和转换角度（按 Ctrl+C 停止）")
        print("-" * 60)
        print(f"{'关节':<8} {'符号转换':<12}")
        print("-" * 60)
        
        # 显示转换配置
        for i in range(6):
            sign_str = "正号(+)" if converter.joint_signs[i] > 0 else "负号(-)"
            print(f"关节{i+1:<4} {sign_str:<12}")
        print("-" * 60)
        print()
        
        while True:
            # 获取 GELLO 角度
            obs = {}
            joint_angles = gello_agent.act(obs)
            
            # 只取前6个关节
            if len(joint_angles) > 6:
                gello_joints = joint_angles[:6]
                gripper = joint_angles[6]
            else:
                gello_joints = joint_angles
                gripper = None
            
            # 转换为 UR 角度
            ur_joints = converter.convert_gello_to_ur(gello_joints)
            
            # 转换为角度显示
            gello_deg = np.degrees(gello_joints)
            ur_deg = np.degrees(ur_joints)
            
            # 打印结果
            print("\n实时角度:")
            print(f"{'关节':<8} {'GELLO(°)':<12} {'UR(°)':<12} {'差值(°)':<12}")
            print("-" * 48)
            for i in range(6):
                diff = ur_deg[i] - gello_deg[i]
                print(f"关节{i+1:<4} {gello_deg[i]:>10.1f}   {ur_deg[i]:>10.1f}   {diff:>10.1f}")
            
            if gripper is not None:
                print(f"\n夹爪: {gripper:.3f}")
            
            # 参考目标
            print("\n参考目标（当前 GELLO 位置应对应 UR 的零位）:")
            ur_target = np.array([0, -90, -90, -90, 90, 0])
            print(f"目标 UR: {' '.join([f'{a:>6.1f}' for a in ur_target])}°")
            print(f"当前 UR: {' '.join([f'{a:>6.1f}' for a in ur_deg])}°")
            print(f"误差:    {' '.join([f'{a:>6.1f}' for a in (ur_deg - ur_target)])}°")
            
            time.sleep(0.5)
            
    except KeyboardInterrupt:
        print("\n\n程序已停止")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
