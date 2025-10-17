#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UR5E目标导纳力控制
可以设定目标位姿，机械臂以导纳控制方式柔顺移动到目标位置
支持在线修改目标位姿，具有相同的力控柔顺特性
"""

try:
    import rtde_control
    import rtde_receive
    RTDE_AVAILABLE = True
except ImportError:
    RTDE_AVAILABLE = False

import numpy as np
import time
import threading
import json


class TargetAdmittanceController:
    """目标导纳控制器"""
    
    def __init__(self, robot_ip):
        self.robot_ip = robot_ip
        self.rtde_c = None
        self.rtde_r = None
        self.connected = False
        
        # 位姿管理
        self.current_pose = None
        self.target_pose = None
        self.initial_pose = None
        
        # 运动状态
        self.is_moving_to_target = False
        self.target_reached_threshold = 0.01  # 到达目标的距离阈值(m)
        self.target_reached = False
        
        # 增强柔顺性的控制参数
        self.force_scale = 0.006  # 力到速度比例系数 - 高敏感度
        self.torque_scale = 0.06  # 力矩到角速度比例系数
        self.return_scale = 1.2   # 向目标位姿的吸引力系数
        self.damping = 0.4        # 低阻尼，更自由的运动
        
        # 自适应参数
        self.adaptive_gain = True  # 是否使用自适应增益
        self.distance_scale_factor = 2.0  # 距离目标越近，回复力越强
        
        # 力传感器零点
        self.force_bias = np.zeros(6)
        self.bias_calibrated = False
        
        # 安全限制
        self.max_linear_vel = 0.4
        self.max_angular_vel = 0.6
        self.max_displacement_from_target = 0.3  # 相对于目标位姿的最大位移
        
        # 控制状态
        self.current_velocity = np.zeros(6)
        self.control_running = False
        self.control_thread = None
        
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
                self.initial_pose = np.array(self.rtde_r.getActualTCPPose())
                self.current_pose = self.initial_pose.copy()
                self.target_pose = self.initial_pose.copy()  # 默认目标为初始位姿
                
                print(f"✓ 连接成功")
                print(f"✓ 初始位姿: {self.initial_pose}")
                
                return True
            else:
                print("✗ 连接失败")
                return False
                
        except Exception as e:
            print(f"连接错误: {e}")
            return False
    
    def disconnect(self):
        """断开连接"""
        self.stop_control()
        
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
            if i % 10 == 0:
                print(f"进度: {i+1}/{samples}")
        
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
    
    def set_target_pose(self, target_pose):
        """设置目标位姿"""
        if isinstance(target_pose, list):
            target_pose = np.array(target_pose)
        
        self.target_pose = target_pose.copy()
        self.target_reached = False
        print(f"✓ 目标位姿已设置: {target_pose}")
        
        # 计算到目标的距离
        if self.current_pose is not None:
            distance = np.linalg.norm(self.current_pose[:3] - self.target_pose[:3])
            print(f"  距离目标: {distance:.3f}m")
    
    def set_target_relative(self, relative_pose):
        """设置相对于当前位姿的目标位姿"""
        if not self.connected:
            print("请先连接机械臂")
            return False
        
        current = np.array(self.rtde_r.getActualTCPPose())
        target = current + np.array(relative_pose)
        self.set_target_pose(target)
        return True
    
    def move_to_position(self, position, keep_orientation=True):
        """移动到指定位置，可选择是否保持当前姿态"""
        if not self.connected:
            print("请先连接机械臂")
            return False
        
        current = np.array(self.rtde_r.getActualTCPPose())
        
        if keep_orientation:
            # 保持当前姿态，只改变位置
            target = current.copy()
            target[:3] = position
        else:
            # position应该是6维的完整位姿
            target = np.array(position)
        
        self.set_target_pose(target)
        return True
    
    def calculate_target_admittance_velocity(self):
        """计算向目标位姿的导纳速度"""
        # 获取当前力和位姿
        force = self.get_force()
        if force is None:
            return np.zeros(6)
        
        self.current_pose = np.array(self.rtde_r.getActualTCPPose())
        
        # 计算相对于目标位姿的误差
        target_error = self.target_pose - self.current_pose
        
        # 分离力和力矩
        external_force = force[:3]  # Fx, Fy, Fz
        external_torque = force[3:]  # Mx, My, Mz
        
        # 分离位置和姿态误差
        position_error = target_error[:3]  # x, y, z
        orientation_error = target_error[3:]  # rx, ry, rz
        
        # 计算到目标的距离
        distance_to_target = np.linalg.norm(position_error)
        
        # 自适应增益：距离目标越近，对外力越敏感，对目标吸引力越强
        if self.adaptive_gain:
            # 外力敏感度随距离增加（远离目标时更容易被外力影响）
            force_gain = 1.0 + distance_to_target * 0.5
            # 目标吸引力随距离减小而增强（接近目标时更精确）
            target_gain = self.distance_scale_factor / (1.0 + distance_to_target)
        else:
            force_gain = 1.0
            target_gain = 1.0
        
        # 非线性力响应
        force_magnitude = np.linalg.norm(external_force)
        if force_magnitude > 0:
            nonlinear_gain = 1.0 + 1.5 / (1.0 + force_magnitude/3.0)
        else:
            nonlinear_gain = 1.0
        
        # 计算外力导致的速度
        force_velocity = external_force * self.force_scale * force_gain * nonlinear_gain
        torque_velocity = external_torque * self.torque_scale * force_gain * nonlinear_gain
        
        # 计算向目标位姿的吸引速度
        target_velocity_linear = position_error * self.return_scale * target_gain
        target_velocity_angular = orientation_error * self.return_scale * target_gain
        
        # 总速度 = 外力速度 + 目标吸引速度
        total_velocity = np.concatenate([
            force_velocity + target_velocity_linear,
            torque_velocity + target_velocity_angular
        ])
        
        # 智能阻尼：对外力响应减少阻尼，对目标运动使用适中阻尼
        force_component = np.concatenate([force_velocity, torque_velocity])
        target_component = np.concatenate([target_velocity_linear, target_velocity_angular])
        
        damped_force = force_component * (1.0 - self.damping * 0.2)
        damped_target = target_component * self.damping
        
        final_velocity = damped_force + damped_target
        
        # 速度限制
        final_velocity[:3] = np.clip(final_velocity[:3], 
                                   -self.max_linear_vel, self.max_linear_vel)
        final_velocity[3:] = np.clip(final_velocity[3:], 
                                   -self.max_angular_vel, self.max_angular_vel)
        
        # 检查是否到达目标
        if distance_to_target < self.target_reached_threshold:
            if not self.target_reached:
                self.target_reached = True
                print(f"\n✓ 已到达目标位姿！距离: {distance_to_target:.4f}m")
        else:
            self.target_reached = False
        
        # 安全检查：相对于目标的位移限制
        if distance_to_target > self.max_displacement_from_target:
            print(f"\r距目标过远: {distance_to_target:.3f}m，减速中", end='')
            final_velocity *= 0.5
        
        return final_velocity
    
    def control_loop(self):
        """控制循环"""
        print("目标导纳控制已启动")
        print("机械臂现在会柔顺地向目标位姿移动，同时响应外力")
        
        loop_count = 0
        last_print_time = time.time()
        
        try:
            while self.control_running:
                loop_start = time.time()
                
                # 计算导纳控制速度
                velocity = self.calculate_target_admittance_velocity()
                
                if velocity is not None:
                    # 发送速度命令
                    self.rtde_c.speedL(velocity.tolist(), acceleration=4.0, time=0.04)
                
                # 每100个循环或每秒打印一次状态
                current_time = time.time()
                if loop_count % 100 == 0 or (current_time - last_print_time) >= 1.0:
                    force = self.get_force()
                    target_error = self.target_pose - self.current_pose
                    distance = np.linalg.norm(target_error[:3])
                    
                    status = "到达目标" if self.target_reached else f"向目标移动"
                    
                    print(f"时间: {current_time-self.control_start_time:4.0f}s | "
                          f"距目标: {distance:6.3f}m | "
                          f"力: [{force[0]:5.1f},{force[1]:5.1f},{force[2]:5.1f}]N | "
                          f"{status}")
                    
                    last_print_time = current_time
                
                loop_count += 1
                
                # 控制频率
                elapsed = time.time() - loop_start
                sleep_time = max(0, 0.008 - elapsed)  # 125Hz
                time.sleep(sleep_time)
                
        except Exception as e:
            print(f"控制循环错误: {e}")
        
        # 停止运动
        if self.connected:
            self.rtde_c.speedStop()
        
        print("目标导纳控制已停止")
    
    def start_control(self):
        """启动控制"""
        if not self.connected:
            print("请先连接机械臂")
            return False
        
        if not self.bias_calibrated:
            print("请先校准力传感器")
            return False
        
        if self.control_running:
            print("控制器已在运行")
            return False
        
        self.control_running = True
        self.control_start_time = time.time()
        self.control_thread = threading.Thread(target=self.control_loop)
        self.control_thread.daemon = True
        self.control_thread.start()
        
        return True
    
    def stop_control(self):
        """停止控制"""
        if self.control_running:
            self.control_running = False
            if self.control_thread:
                self.control_thread.join(timeout=2.0)
            
            if self.connected and self.rtde_c:
                try:
                    self.rtde_c.speedStop()
                except:
                    pass
    
    def save_pose(self, name):
        """保存当前位姿"""
        if not self.connected:
            print("请先连接机械臂")
            return False
        
        current = self.rtde_r.getActualTCPPose()
        
        try:
            # 保存到JSON文件
            try:
                with open('saved_poses.json', 'r') as f:
                    poses = json.load(f)
            except FileNotFoundError:
                poses = {}
            
            poses[name] = current
            
            with open('saved_poses.json', 'w') as f:
                json.dump(poses, f, indent=2)
            
            print(f"✓ 位姿 '{name}' 已保存: {current}")
            return True
            
        except Exception as e:
            print(f"保存失败: {e}")
            return False
    
    def load_pose(self, name):
        """加载保存的位姿作为目标"""
        try:
            with open('saved_poses.json', 'r') as f:
                poses = json.load(f)
            
            if name in poses:
                self.set_target_pose(poses[name])
                print(f"✓ 已加载位姿 '{name}' 作为目标")
                return True
            else:
                print(f"未找到保存的位姿 '{name}'")
                return False
                
        except FileNotFoundError:
            print("未找到保存的位姿文件")
            return False
        except Exception as e:
            print(f"加载失败: {e}")
            return False
    
    def list_saved_poses(self):
        """列出所有保存的位姿"""
        try:
            with open('saved_poses.json', 'r') as f:
                poses = json.load(f)
            
            if poses:
                print("\n已保存的位姿:")
                for name, pose in poses.items():
                    print(f"  {name}: {pose}")
            else:
                print("没有保存的位姿")
                
        except FileNotFoundError:
            print("未找到保存的位姿文件")
        except Exception as e:
            print(f"读取失败: {e}")


def main():
    """主函数"""
    robot_ip = "192.168.3.4"
    
    controller = TargetAdmittanceController(robot_ip)
    
    try:
        # 连接
        if not controller.connect():
            return
        
        while True:
            print("\n=== 目标导纳控制系统 ===")
            print("1. 校准力传感器")
            print("2. 设置目标位姿")
            print("3. 快速位置设置")
            print("4. 启动控制")
            print("5. 停止控制")
            print("6. 位姿管理")
            print("7. 参数调整")
            print("8. 状态查看")
            print("9. 退出")
            
            choice = input("\n选择操作 (1-9): ").strip()
            
            if choice == '1':
                controller.calibrate_force_bias()
            
            elif choice == '2':
                print("\n=== 目标位姿设置 ===")
                print("1. 手动输入完整位姿 [x,y,z,rx,ry,rz]")
                print("2. 相对当前位置设置偏移")
                print("3. 设置为当前位姿")
                print("4. 回到初始位姿")
                
                sub_choice = input("选择 (1-4): ").strip()
                
                if sub_choice == '1':
                    try:
                        pose_str = input("输入目标位姿 [x,y,z,rx,ry,rz]: ")
                        target_pose = eval(pose_str)
                        controller.set_target_pose(target_pose)
                    except:
                        print("输入格式错误")
                
                elif sub_choice == '2':
                    try:
                        offset_str = input("输入位置偏移 [dx,dy,dz,drx,dry,drz]: ")
                        offset = eval(offset_str)
                        controller.set_target_relative(offset)
                    except:
                        print("输入格式错误")
                
                elif sub_choice == '3':
                    current = controller.rtde_r.getActualTCPPose()
                    controller.set_target_pose(current)
                
                elif sub_choice == '4':
                    controller.set_target_pose(controller.initial_pose)
            
            elif choice == '3':
                print("\n=== 快速位置设置 ===")
                print("相对于当前位置移动:")
                print("1. 前进 10cm")
                print("2. 后退 10cm") 
                print("3. 左移 10cm")
                print("4. 右移 10cm")
                print("5. 上升 10cm")
                print("6. 下降 10cm")
                
                sub_choice = input("选择 (1-6): ").strip()
                
                moves = {
                    '1': [0.1, 0, 0, 0, 0, 0],   # 前进
                    '2': [-0.1, 0, 0, 0, 0, 0],  # 后退
                    '3': [0, 0.1, 0, 0, 0, 0],   # 左移
                    '4': [0, -0.1, 0, 0, 0, 0],  # 右移
                    '5': [0, 0, 0.1, 0, 0, 0],   # 上升
                    '6': [0, 0, -0.1, 0, 0, 0]   # 下降
                }
                
                if sub_choice in moves:
                    controller.set_target_relative(moves[sub_choice])
            
            elif choice == '4':
                if controller.start_control():
                    print("控制已启动，输入任意键停止...")
                    input()
                    controller.stop_control()
            
            elif choice == '5':
                controller.stop_control()
            
            elif choice == '6':
                print("\n=== 位姿管理 ===")
                print("1. 保存当前位姿")
                print("2. 加载保存的位姿")
                print("3. 列出所有保存的位姿")
                
                sub_choice = input("选择 (1-3): ").strip()
                
                if sub_choice == '1':
                    name = input("输入位姿名称: ").strip()
                    if name:
                        controller.save_pose(name)
                
                elif sub_choice == '2':
                    controller.list_saved_poses()
                    name = input("输入要加载的位姿名称: ").strip()
                    if name:
                        controller.load_pose(name)
                
                elif sub_choice == '3':
                    controller.list_saved_poses()
            
            elif choice == '7':
                print(f"\n当前参数:")
                print(f"  力比例系数: {controller.force_scale}")
                print(f"  回复力系数: {controller.return_scale}")
                print(f"  阻尼系数: {controller.damping}")
                print(f"  自适应增益: {controller.adaptive_gain}")
                
                try:
                    new_force = input(f"新力比例系数(当前{controller.force_scale}, 回车跳过): ")
                    if new_force:
                        controller.force_scale = float(new_force)
                    
                    new_return = input(f"新回复力系数(当前{controller.return_scale}, 回车跳过): ")
                    if new_return:
                        controller.return_scale = float(new_return)
                    
                    new_damping = input(f"新阻尼系数(当前{controller.damping}, 回车跳过): ")
                    if new_damping:
                        controller.damping = float(new_damping)
                    
                    print("参数已更新")
                except ValueError:
                    print("输入错误")
            
            elif choice == '8':
                if controller.connected:
                    current = np.array(controller.rtde_r.getActualTCPPose())
                    force = controller.get_force()
                    target_distance = np.linalg.norm(current[:3] - controller.target_pose[:3])
                    
                    print(f"\n=== 当前状态 ===")
                    print(f"当前位姿: {current}")
                    print(f"目标位姿: {controller.target_pose}")
                    print(f"距离目标: {target_distance:.3f}m")
                    print(f"当前力: {force}")
                    print(f"控制运行: {'是' if controller.control_running else '否'}")
                    print(f"已到达目标: {'是' if controller.target_reached else '否'}")
            
            elif choice == '9':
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