#!/usr/bin/env python3
"""
使用 GELLO 设备通过 RTDE 控制 UR 机械臂
使用 servoj 命令实现实时跟随控制
"""

import time
import numpy as np
from gello.agents.gello_agent import GelloAgent
import rtde_control
import rtde_receive

class URGelloController:
    def __init__(self, ur_ip: str, gello_port: str):
        """
        初始化 UR 机械臂和 GELLO 控制器
        
        Args:
            ur_ip: UR 机械臂的 IP 地址
            gello_port: GELLO 设备的串口
        """
        self.ur_ip = ur_ip
        self.gello_port = gello_port
        
        # 初始化 RTDE 连接
        print(f"正在连接 UR 机械臂 ({ur_ip})...")
        self.rtde_c = rtde_control.RTDEControlInterface(ur_ip)
        self.rtde_r = rtde_receive.RTDEReceiveInterface(ur_ip)
        print("UR 机械臂连接成功！")
        
        # 初始化 GELLO 设备
        print(f"正在初始化 GELLO 设备 ({gello_port})...")
        self.gello_agent = GelloAgent(port=gello_port)
        print("GELLO 设备初始化成功！")
        
        # servoj 参数
        self.time_step = 0.008  # 控制周期 8ms (125Hz)
        self.lookahead_time = 0.1  # 前瞻时间
        self.gain = 300  # 增益
        
        # GELLO 到 UR 的符号映射和偏移
        # 根据当前状态: GELLO=[1.7, 89.3, 100.1, 79.7, -93.3, -2.8]° 对应 UR=[0, -90, -90, -90, 90, 0]°
        self.joint_signs = np.array([1, 1, 1, 1, 1, 1])  # 全部改为正号
        self.joint_offsets = np.array([-360, -180, -180, -180, -270, 0])  # 偏移来对齐初始位置
        
        # 移动到初始位置 [0, -90, -90, -90, 90, 0]
        print("正在移动到初始位置 [0, -90, -90, -90, 90, 0]°...")
        initial_position = np.radians([0, -90, -90, -90, 90, 0])
        self.rtde_c.moveJ(initial_position.tolist(), 1.05, 1.4)
        print("已到达初始位置")
        
    def get_gello_joint_angles(self) -> np.ndarray:
        """
        获取 GELLO 的关节角度（只返回前6个关节，不包含夹爪）
        并应用符号转换，使其匹配 UR 机械臂的坐标系

        Returns:
            6个关节的角度数组（弧度），已转换为 UR 坐标系
        """
        obs = {}
        joint_angles = self.gello_agent.act(obs)

        # 只取前6个关节，去除夹爪
        if len(joint_angles) > 6:
            gello_joints = joint_angles[:6]
        else:
            gello_joints = joint_angles

        # 应用符号转换和偏移
        ur_joints = gello_joints * self.joint_signs + np.radians(self.joint_offsets)

        return ur_joints
    
    def get_ur_joint_angles(self) -> np.ndarray:
        """
        获取 UR 机械臂当前的关节角度
        
        Returns:
            6个关节的角度数组（弧度）
        """
        return np.array(self.rtde_r.getActualQ())
    
    def run_servoj_control(self, duration: float | None = None, enable_gripper: bool = False):
        """
        运行 servoj 控制循环
        
        Args:
            duration: 运行时长（秒），None 表示一直运行直到 Ctrl+C
            enable_gripper: 是否启用夹爪控制（如果有）
        """
        print("\n开始 servoj 控制...")
        print("关节编号:    1      2      3      4      5      6")
        print("-" * 60)
        print("按 Ctrl+C 停止控制\n")
        
        start_time = time.time()
        iteration = 0
        
        try:
            while True:
                loop_start = time.time()
                
                # 获取 GELLO 目标角度
                target_q = self.get_gello_joint_angles()
                
                # 获取当前 UR 角度（用于显示）
                current_q = self.get_ur_joint_angles()
                
                # 发送 servoj 命令
                self.rtde_c.servoJ(
                    target_q.tolist(),
                    0.0,  # velocity
                    0.0,  # acceleration
                    self.time_step,
                    self.lookahead_time,
                    self.gain
                )
                
                # 每10次迭代打印一次状态
                if iteration % 10 == 0:
                    target_deg = np.degrees(target_q)
                    current_deg = np.degrees(current_q)
                    error_deg = np.degrees(target_q - current_q)
                    
                    print(f"目标角度: {' '.join([f'{a:6.1f}' for a in target_deg])}")
                    print(f"当前角度: {' '.join([f'{a:6.1f}' for a in current_deg])}")
                    print(f"误差:     {' '.join([f'{a:6.1f}' for a in error_deg])}")
                    print("-" * 60)
                
                iteration += 1
                
                # 检查是否达到运行时长
                if duration is not None and (time.time() - start_time) >= duration:
                    print(f"\n已运行 {duration} 秒，停止控制")
                    break
                
                # 控制周期
                elapsed = time.time() - loop_start
                if elapsed < self.time_step:
                    time.sleep(self.time_step - elapsed)
                else:
                    print(f"警告: 控制周期超时 ({elapsed*1000:.1f}ms > {self.time_step*1000:.1f}ms)")
                    
        except KeyboardInterrupt:
            print("\n\n用户中断，停止控制")
        finally:
            # 停止机械臂运动
            self.rtde_c.servoStop()
            print("机械臂已停止")
    
    def run_with_position_limit(self, max_error: float = 0.1):
        """
        运行控制，但限制最大位置变化，提高安全性
        
        Args:
            max_error: 单次最大角度变化（弧度），约5.7度
        """
        print("\n开始安全 servoj 控制（带位置限制）...")
        print(f"最大单次变化: {np.degrees(max_error):.1f}°")
        print("按 Ctrl+C 停止控制\n")
        
        last_target = self.get_ur_joint_angles()
        iteration = 0
        
        try:
            while True:
                loop_start = time.time()
                
                # 获取 GELLO 目标角度
                gello_q = self.get_gello_joint_angles()
                
                # 限制变化速度
                delta = gello_q - last_target
                delta_limited = np.clip(delta, -max_error, max_error)
                target_q = last_target + delta_limited
                
                # 发送 servoj 命令
                self.rtde_c.servoJ(
                    target_q.tolist(),
                    0.0,  # velocity
                    0.0,  # acceleration
                    self.time_step,
                    self.lookahead_time,
                    self.gain
                )
                
                last_target = target_q
                
                # 显示状态
                if iteration % 10 == 0:
                    current_q = self.get_ur_joint_angles()
                    print(f"目标: {' '.join([f'{np.degrees(a):6.1f}' for a in target_q])}°")
                    print(f"当前: {' '.join([f'{np.degrees(a):6.1f}' for a in current_q])}°")
                
                iteration += 1
                
                # 控制周期
                elapsed = time.time() - loop_start
                if elapsed < self.time_step:
                    time.sleep(self.time_step - elapsed)
                    
        except KeyboardInterrupt:
            print("\n\n用户中断，停止控制")
        finally:
            self.rtde_c.servoStop()
            print("机械臂已停止")
    
    def close(self):
        """关闭连接"""
        self.rtde_c.stopScript()
        self.rtde_c.disconnect()
        print("连接已关闭")


def main():
    # 配置参数
    UR_IP = "192.168.3.4"  # 修改为您的 UR 机械臂 IP 地址
    
    # 自动检测 GELLO 端口
    import glob
    usb_ports = glob.glob("/dev/serial/by-id/*")
    
    if len(usb_ports) == 0:
        print("错误: 未找到 GELLO 设备端口")
        return
    
    GELLO_PORT = usb_ports[0]
    print(f"检测到 GELLO 端口: {GELLO_PORT}")
    
    try:
        # 创建控制器
        controller = URGelloController(ur_ip=UR_IP, gello_port=GELLO_PORT)
        
        # 选择控制模式
        print("\n选择控制模式:")
        print("1. 标准 servoj 控制（直接跟随）")
        print("2. 安全模式（限制变化速度）")
        
        choice = input("请选择 (1/2，默认2): ").strip() or "2"
        
        if choice == "1":
            controller.run_servoj_control()
        else:
            max_error_deg = float(input("最大单次变化角度(度，默认5.7): ").strip() or "5.7")
            max_error_rad = np.radians(max_error_deg)
            controller.run_with_position_limit(max_error=max_error_rad)
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if 'controller' in locals():
            controller.close()


if __name__ == "__main__":
    main()
