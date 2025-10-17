#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UR5E简单目标导纳控制
简化版本，快速设置目标并以柔顺方式移动过去
"""

try:
    import rtde_control
    import rtde_receive
    RTDE_AVAILABLE = True
except ImportError:
    RTDE_AVAILABLE = False

import numpy as np
import time


class SimpleTargetController:
    """简单目标控制器"""
    
    def __init__(self, robot_ip):
        self.robot_ip = robot_ip
        self.rtde_c = None
        self.rtde_r = None
        self.connected = False
        
        # 位姿
        self.current_pose = None
        self.target_pose = None
        
        # 高柔顺性参数
        self.force_scale = 0.008     # 外力敏感度
        self.target_attract = 2.0    # 目标吸引力
        self.damping = 0.3          # 低阻尼
        
        # 力传感器零点
        self.force_bias = np.zeros(6)
        self.bias_calibrated = False
        
        # 安全限制
        self.max_vel = 0.4
        self.target_threshold = 0.015  # 到达目标的阈值
    
    def connect(self):
        """连接机械臂"""
        if not RTDE_AVAILABLE:
            print("ur-rtde库未安装")
            return False
        
        try:
            print(f"连接中... {self.robot_ip}")
            
            self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
            self.rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
            
            if self.rtde_r.isConnected() and self.rtde_c.isConnected():
                self.connected = True
                self.current_pose = np.array(self.rtde_r.getActualTCPPose())
                self.target_pose = self.current_pose.copy()
                
                print(f"✓ 连接成功")
                print(f"✓ 当前位姿: {self.current_pose}")
                return True
            else:
                print("✗ 连接失败")
                return False
                
        except Exception as e:
            print(f"连接错误: {e}")
            return False
    
    def disconnect(self):
        """断开连接"""
        if self.rtde_c:
            try:
                self.rtde_c.speedStop()
            except:
                pass
        
        try:
            if self.rtde_r:
                self.rtde_r.disconnect()
            if self.rtde_c:
                self.rtde_c.disconnect()
        except:
            pass
        
        self.connected = False
        print("已断开连接")
    
    def calibrate(self, samples=30):
        """快速校准"""
        if not self.connected:
            return False
        
        print("快速校准中...")
        forces = []
        for i in range(samples):
            force = np.array(self.rtde_r.getActualTCPForce())
            forces.append(force)
            time.sleep(0.01)
        
        self.force_bias = np.mean(forces, axis=0)
        self.bias_calibrated = True
        print(f"✓ 校准完成")
        return True
    
    def get_force(self):
        """获取力传感器数据"""
        if not self.connected:
            return None
        
        raw_force = np.array(self.rtde_r.getActualTCPForce())
        if self.bias_calibrated:
            return raw_force - self.force_bias
        return raw_force
    
    def set_target(self, target):
        """设置目标位姿"""
        self.target_pose = np.array(target)
        distance = np.linalg.norm(self.current_pose[:3] - self.target_pose[:3])
        print(f"✓ 目标设置完成，距离: {distance:.3f}m")
    
    def move_relative(self, dx=0, dy=0, dz=0, drx=0, dry=0, drz=0):
        """相对移动"""
        if not self.connected:
            return False
        
        current = np.array(self.rtde_r.getActualTCPPose())
        offset = np.array([dx, dy, dz, drx, dry, drz])
        target = current + offset
        self.set_target(target)
        return True
    
    def calculate_velocity(self):
        """计算控制速度"""
        force = self.get_force()
        if force is None:
            return np.zeros(6)
        
        self.current_pose = np.array(self.rtde_r.getActualTCPPose())
        
        # 到目标的误差
        target_error = self.target_pose - self.current_pose
        distance = np.linalg.norm(target_error[:3])
        
        # 外力响应
        external_force = force[:3]
        force_velocity = external_force * self.force_scale
        
        # 向目标的吸引力（距离越远吸引力越强）
        target_velocity = target_error[:3] * self.target_attract
        
        # 组合速度
        linear_vel = force_velocity + target_velocity
        angular_vel = target_error[3:] * self.target_attract * 0.5
        
        # 组合并应用阻尼
        total_vel = np.concatenate([linear_vel, angular_vel]) * self.damping
        
        # 速度限制
        total_vel[:3] = np.clip(total_vel[:3], -self.max_vel, self.max_vel)
        total_vel[3:] = np.clip(total_vel[3:], -self.max_vel*0.8, self.max_vel*0.8)
        
        # 检查是否到达目标
        if distance < self.target_threshold:
            total_vel *= 0.1  # 接近目标时减速
        
        return total_vel
    
    def run_to_target(self, timeout=30):
        """运行到目标位姿"""
        if not self.connected or not self.bias_calibrated:
            print("请先连接并校准")
            return False
        
        print(f"开始向目标移动 (最多{timeout}秒)")
        print("机械臂会柔顺地向目标移动，同时响应外力")
        print("按 Ctrl+C 可提前停止")
        print("-" * 50)
        
        start_time = time.time()
        reached = False
        
        try:
            while time.time() - start_time < timeout:
                # 计算控制速度
                velocity = self.calculate_velocity()
                
                # 发送速度命令
                self.rtde_c.speedL(velocity.tolist(), acceleration=5.0, time=0.05)
                
                # 更新状态
                distance = np.linalg.norm(self.current_pose[:3] - self.target_pose[:3])
                force = self.get_force()
                force_mag = np.linalg.norm(force[:3])
                
                # 检查是否到达
                if distance < self.target_threshold and not reached:
                    reached = True
                    print(f"\n✓ 已到达目标！最终距离: {distance:.4f}m")
                
                # 显示状态
                elapsed = time.time() - start_time
                status = "已到达" if reached else "移动中"
                print(f"时间: {elapsed:4.0f}s | 距离: {distance:6.3f}m | "
                      f"外力: {force_mag:5.1f}N | {status}", end='\r')
                
                # 如果到达目标且无外力，可以提前结束
                if reached and force_mag < 2.0:
                    time.sleep(1.0)  # 稳定1秒
                    break
                
                time.sleep(0.02)  # 50Hz控制频率
                
        except KeyboardInterrupt:
            print("\n用户停止")
        
        # 停止运动
        self.rtde_c.speedStop()
        print(f"\n运动完成")
        
        return reached


def main():
    """主函数"""
    robot_ip = "192.168.3.4"
    controller = SimpleTargetController(robot_ip)
    
    try:
        # 连接并校准
        if not controller.connect():
            return
        
        controller.calibrate()
        
        while True:
            print("\n=== 简单目标导纳控制 ===")
            print("1. 相对移动 (输入偏移)")
            print("2. 快速移动选项")
            print("3. 设置完整目标位姿")
            print("4. 回到当前位置")
            print("5. 参数调整")
            print("6. 查看状态")
            print("7. 退出")
            
            choice = input("选择 (1-7): ").strip()
            
            if choice == '1':
                print("输入相对移动距离 (米):")
                try:
                    dx = float(input("X方向 (前后): ") or "0")
                    dy = float(input("Y方向 (左右): ") or "0") 
                    dz = float(input("Z方向 (上下): ") or "0")
                    
                    controller.move_relative(dx, dy, dz)
                    
                    if input("开始移动? (y/n): ").lower() == 'y':
                        controller.run_to_target()
                except ValueError:
                    print("输入错误")
            
            elif choice == '2':
                print("\n快速移动选项:")
                print("1. 前进 5cm    2. 后退 5cm")
                print("3. 左移 5cm    4. 右移 5cm") 
                print("5. 上升 5cm    6. 下降 5cm")
                
                quick_choice = input("选择 (1-6): ").strip()
                moves = {
                    '1': (0.05, 0, 0), '2': (-0.05, 0, 0),
                    '3': (0, 0.05, 0), '4': (0, -0.05, 0),
                    '5': (0, 0, 0.05), '6': (0, 0, -0.05)
                }
                
                if quick_choice in moves:
                    dx, dy, dz = moves[quick_choice]
                    controller.move_relative(dx, dy, dz)
                    controller.run_to_target()
            
            elif choice == '3':
                try:
                    pose_str = input("输入目标位姿 [x,y,z,rx,ry,rz]: ")
                    target = eval(pose_str)
                    controller.set_target(target)
                    
                    if input("开始移动? (y/n): ").lower() == 'y':
                        controller.run_to_target()
                except:
                    print("输入格式错误")
            
            elif choice == '4':
                current = controller.rtde_r.getActualTCPPose()
                controller.set_target(current)
                print("目标已设为当前位置")
            
            elif choice == '5':
                print(f"\n当前参数:")
                print(f"外力敏感度: {controller.force_scale}")
                print(f"目标吸引力: {controller.target_attract}")
                print(f"阻尼系数: {controller.damping}")
                
                print("\n预设:")
                print("1. 超敏感 (外力优先)")
                print("2. 平衡模式")  
                print("3. 目标优先 (快速到达)")
                
                param_choice = input("选择 (1-3): ").strip()
                
                if param_choice == '1':
                    controller.force_scale = 0.012
                    controller.target_attract = 1.0
                    controller.damping = 0.2
                elif param_choice == '2':
                    controller.force_scale = 0.008
                    controller.target_attract = 2.0
                    controller.damping = 0.3
                elif param_choice == '3':
                    controller.force_scale = 0.004
                    controller.target_attract = 4.0
                    controller.damping = 0.5
                
                print("参数已更新")
            
            elif choice == '6':
                current = np.array(controller.rtde_r.getActualTCPPose())
                distance = np.linalg.norm(current[:3] - controller.target_pose[:3])
                force = controller.get_force()
                
                print(f"\n当前位姿: {current}")
                print(f"目标位姿: {controller.target_pose}")
                print(f"距离目标: {distance:.3f}m")
                print(f"当前外力: {force[:3]}")
                print(f"力大小: {np.linalg.norm(force[:3]):.1f}N")
            
            elif choice == '7':
                break
            
            else:
                print("无效选择")
    
    except Exception as e:
        print(f"程序错误: {e}")
    
    finally:
        controller.disconnect()


if __name__ == "__main__":
    if RTDE_AVAILABLE:
        main()
    else:
        print("ur-rtde库未安装")
        print("请运行: pip install ur-rtde")