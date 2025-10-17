#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UR5E简化导纳力控制
更简单的实现，便于理解和调试
"""

try:
    import rtde_control
    import rtde_receive
    RTDE_AVAILABLE = True
except ImportError:
    RTDE_AVAILABLE = False

import numpy as np
import time


class SimpleAdmittanceController:
    """简化导纳控制器"""
    
    def __init__(self, robot_ip):
        self.robot_ip = robot_ip
        self.rtde_c = None
        self.rtde_r = None
        self.connected = False
        
        # 初始位姿
        self.home_pose = None
        
        # 简化的控制参数 - 增强柔顺性
        self.force_scale = 0.005  # 力到速度的比例系数 (m/s per N) - 增加5倍
        self.torque_scale = 0.05  # 力矩到角速度的比例系数 (rad/s per Nm) - 增加5倍
        self.return_scale = 0.8   # 回复力比例系数 - 减小回复力
        self.damping = 0.5        # 阻尼系数 - 降低阻尼让运动更自由
        
        # 力传感器零点
        self.force_bias = np.zeros(6)
        self.bias_calibrated = False
        
        # 安全限制 - 为高柔顺性调整
        self.max_linear_vel = 0.5   # 最大线速度 m/s - 允许更快响应
        self.max_angular_vel = 0.8  # 最大角速度 rad/s - 允许更快旋转响应
        self.max_displacement = 0.25  # 最大位移 m - 允许更大位移
        
        # 当前速度
        self.current_velocity = np.zeros(6)
    
    def connect(self):
        """连接机械臂"""
        if not RTDE_AVAILABLE:
            print("错误: ur-rtde库未安装")
            return False
        
        try:
            print(f"连接中... {self.robot_ip}")
            
            self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
            self.rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
            
            if self.rtde_r.isConnected() and self.rtde_c.isConnected():
                self.connected = True
                
                # 记录初始位姿
                self.home_pose = np.array(self.rtde_r.getActualTCPPose())
                print(f"✓ 连接成功")
                print(f"✓ 初始位姿: {self.home_pose}")
                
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
                self.rtde_c.stopScript()
            except:
                pass
        
        if self.rtde_r:
            try:
                self.rtde_r.disconnect()
            except:
                pass
        
        if self.rtde_c:
            try:
                self.rtde_c.disconnect()
            except:
                pass
        
        self.connected = False
        print("已断开连接")
    
    def calibrate_force_bias(self, samples=50):
        """校准力传感器零点"""
        if not self.connected:
            print("请先连接机械臂")
            return False
        
        print(f"校准力传感器零点... ({samples}个样本)")
        print("请确保末端没有接触物体")
        
        forces = []
        for i in range(samples):
            force = np.array(self.rtde_r.getActualTCPForce())
            forces.append(force)
            time.sleep(0.02)
        
        self.force_bias = np.mean(forces, axis=0)
        self.bias_calibrated = True
        
        print(f"✓ 校准完成，零点: {self.force_bias}")
        return True
    
    def get_force(self):
        """获取补偿后的力传感器数据"""
        if not self.connected:
            return None
        
        raw_force = np.array(self.rtde_r.getActualTCPForce())
        
        if self.bias_calibrated:
            return raw_force - self.force_bias
        else:
            return raw_force
    
    def calculate_admittance_velocity(self):
        """计算导纳速度"""
        # 获取当前力和位姿
        force = self.get_force()
        if force is None:
            return np.zeros(6)
        
        current_pose = np.array(self.rtde_r.getActualTCPPose())
        
        # 计算位置误差（相对于初始位姿）
        pose_error = current_pose - self.home_pose
        
        # 分离力和力矩
        external_force = force[:3]  # Fx, Fy, Fz
        external_torque = force[3:]  # Mx, My, Mz
        
        # 分离位置和姿态误差
        position_error = pose_error[:3]  # x, y, z
        orientation_error = pose_error[3:]  # rx, ry, rz
        
        # 非线性力响应 - 小力高敏感度，大力有限制
        force_magnitude = np.linalg.norm(external_force)
        if force_magnitude > 0:
            # 非线性增益：小力时敏感度更高
            nonlinear_gain = 1.0 + 2.0 / (1.0 + force_magnitude/2.0)
        else:
            nonlinear_gain = 1.0
        
        # 计算外力导致的速度（应用非线性增益）
        force_velocity = external_force * self.force_scale * nonlinear_gain
        torque_velocity = external_torque * self.torque_scale * nonlinear_gain
        
        # 计算回复到初始位姿的速度（弹性力）
        return_velocity_linear = -position_error * self.return_scale
        return_velocity_angular = -orientation_error * self.return_scale
        
        # 总速度 = 外力速度 + 回复速度
        target_velocity = np.concatenate([
            force_velocity + return_velocity_linear,
            torque_velocity + return_velocity_angular
        ])
        
        # 智能阻尼 - 对于外力响应减少阻尼，对于回复运动增加阻尼
        force_response = np.concatenate([force_velocity, torque_velocity])
        return_response = np.concatenate([return_velocity_linear, return_velocity_angular])
        
        # 外力响应使用较少阻尼，回复响应使用标准阻尼
        damped_force_response = force_response * (1.0 - self.damping * 0.3)
        damped_return_response = return_response * self.damping
        
        target_velocity = damped_force_response + damped_return_response
        
        # 速度限制
        target_velocity[:3] = np.clip(target_velocity[:3], 
                                     -self.max_linear_vel, self.max_linear_vel)
        target_velocity[3:] = np.clip(target_velocity[3:], 
                                     -self.max_angular_vel, self.max_angular_vel)
        
        # 安全检查：位移限制 - 放宽限制以允许更大的柔顺运动
        displacement = np.linalg.norm(position_error)
        if displacement > self.max_displacement:
            print(f"\r位移较大: {displacement:.3f}m，适当减速", end='')
            target_velocity *= 0.6  # 轻微减速而不是大幅减速
        
        return target_velocity
    
    def run_admittance_control(self, duration=60):
        """运行导纳控制"""
        if not self.connected:
            print("请先连接机械臂")
            return
        
        if not self.bias_calibrated:
            print("请先校准力传感器")
            return
        
        print(f"启动导纳控制 - {duration}秒")
        print("机械臂现在会对外力产生柔顺响应")
        print("按 Ctrl+C 可提前停止")
        print("-" * 60)
        
        start_time = time.time()
        
        try:
            while time.time() - start_time < duration:
                # 计算期望速度
                velocity = self.calculate_admittance_velocity()
                
                # 发送速度命令 - 使用更短的时间常数提高响应速度
                self.rtde_c.speedL(velocity.tolist(), acceleration=3.0, time=0.05)
                
                # 每秒打印一次状态
                if int(time.time() - start_time) % 1 == 0:
                    force = self.get_force()
                    current_pose = np.array(self.rtde_r.getActualTCPPose())
                    displacement = current_pose - self.home_pose
                    
                    print(f"时间: {time.time()-start_time:4.0f}s | "
                          f"力: [{force[0]:6.1f},{force[1]:6.1f},{force[2]:6.1f}]N | "
                          f"位移: [{displacement[0]:6.3f},{displacement[1]:6.3f},{displacement[2]:6.3f}]m")
                
                time.sleep(0.008)  # 125Hz控制频率，更高的响应速度
                
        except KeyboardInterrupt:
            print("\n用户停止")
        
        # 停止运动
        self.rtde_c.speedStop()
        print("导纳控制已停止")
        
        # 等待机械臂停止
        time.sleep(0.5)
    
    def set_parameters(self, force_scale=None, torque_scale=None, 
                      return_scale=None, damping=None):
        """设置控制参数"""
        if force_scale is not None:
            self.force_scale = force_scale
        if torque_scale is not None:
            self.torque_scale = torque_scale
        if return_scale is not None:
            self.return_scale = return_scale
        if damping is not None:
            self.damping = damping
        
        print("参数已更新:")
        print(f"  力比例系数: {self.force_scale}")
        print(f"  力矩比例系数: {self.torque_scale}")
        print(f"  回复力系数: {self.return_scale}")
        print(f"  阻尼系数: {self.damping}")


def main():
    """主函数"""
    robot_ip = "192.168.3.4"
    
    controller = SimpleAdmittanceController(robot_ip)
    
    try:
        # 连接
        if not controller.connect():
            return
        
        while True:
            print("\n=== 简化导纳控制系统 ===")
            print("1. 校准力传感器")
            print("2. 调整参数")
            print("3. 启动导纳控制")
            print("5. 实时参数调整")
            print("6. 力敏感度测试")
            print("7. 退出")
            
            choice = input("\n选择操作 (1-7): ").strip()
            
            if choice == '1':
                controller.calibrate_force_bias()
            
            elif choice == '2':
                print("\n当前参数:")
                print(f"力比例系数: {controller.force_scale}")
                print(f"力矩比例系数: {controller.torque_scale}")
                print(f"回复力系数: {controller.return_scale}")
                print(f"阻尼系数: {controller.damping}")
                
                print("\n预设参数:")
                print("1. 超柔顺模式 (极高敏感度)")
                print("2. 柔顺模式 (高敏感度)")
                print("3. 标准模式 (中等敏感度)")
                print("4. 硬模式 (低敏感度)")
                
                param_choice = input("选择 (1-4): ").strip()
                
                if param_choice == '1':  # 超柔顺模式
                    controller.set_parameters(
                        force_scale=0.008, torque_scale=0.08,
                        return_scale=0.5, damping=0.3
                    )
                    print("⚠️ 超柔顺模式：机械臂对轻微触碰都会有明显反应")
                elif param_choice == '2':  # 柔顺模式
                    controller.set_parameters(
                        force_scale=0.005, torque_scale=0.05,
                        return_scale=0.8, damping=0.5
                    )
                elif param_choice == '3':  # 标准模式
                    controller.set_parameters(
                        force_scale=0.002, torque_scale=0.02,
                        return_scale=1.5, damping=0.7
                    )
                elif param_choice == '4':  # 硬模式
                    controller.set_parameters(
                        force_scale=0.001, torque_scale=0.01,
                        return_scale=3.0, damping=0.9
                    )
            
            elif choice == '3':
                try:
                    duration = float(input("控制持续时间(秒，默认60): ") or "60")
                    controller.run_admittance_control(duration)
                except ValueError:
                    print("输入无效")
            
            elif choice == '5':
                print("\n=== 实时参数调整 ===\n")
                print("当前参数:")
                print(f"  力比例系数: {controller.force_scale}")
                print(f"  力矩比例系数: {controller.torque_scale}")
                print(f"  回复力系数: {controller.return_scale}")
                print(f"  阻尼系数: {controller.damping}")
                
                try:
                    new_force = float(input(f"\n新力比例系数(当前{controller.force_scale}, 回车跳过): ") or controller.force_scale)
                    new_return = float(input(f"新回复力系数(当前{controller.return_scale}, 回车跳过): ") or controller.return_scale)
                    new_damping = float(input(f"新阻尼系数(当前{controller.damping}, 回车跳过): ") or controller.damping)
                    
                    controller.set_parameters(
                        force_scale=new_force, 
                        return_scale=new_return, 
                        damping=new_damping
                    )
                    print("参数已更新！")
                except ValueError:
                    print("参数输入错误")
            
            elif choice == '6':
                print("力敏感度测试（15秒）...")
                print("请轻轻触碰或推动机械臂末端，观察响应")
                start_time = time.time()
                max_force = 0
                while time.time() - start_time < 15:
                    force = controller.get_force()
                    if force is not None:
                        force_mag = np.linalg.norm(force[:3])
                        max_force = max(max_force, force_mag)
                        
                        # 根据力大小给出反馈
                        if force_mag < 1.0:
                            status = "无接触"
                        elif force_mag < 3.0:
                            status = "轻触"
                        elif force_mag < 8.0:
                            status = "中等力"
                        else:
                            status = "强力"
                        
                        print(f"力: [{force[0]:6.1f},{force[1]:6.1f},{force[2]:6.1f}]N "
                              f"| 大小: {force_mag:6.1f}N | {status} | 最大: {max_force:5.1f}N", end='\r')
                    time.sleep(0.1)
                print(f"\n测试完成，最大检测力: {max_force:.1f}N")
            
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