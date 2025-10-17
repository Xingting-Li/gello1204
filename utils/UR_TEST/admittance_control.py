#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UR5E机械臂导纳力控制实现
基于六轴力传感器的柔顺控制，支持力的柔顺响应并自动回到初始位姿

导纳控制原理：
- 检测外力 -> 计算期望速度/位移 -> 控制机械臂运动
- 当外力消失时，机械臂会逐渐回到初始位姿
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
import signal
import sys


class AdmittanceController:
    """导纳力控制器"""
    
    def __init__(self, robot_ip, control_frequency=125.0):
        """
        初始化导纳控制器
        
        Args:
            robot_ip (str): 机械臂IP地址
            control_frequency (float): 控制频率，默认125Hz
        """
        self.robot_ip = robot_ip
        self.control_frequency = control_frequency
        self.dt = 1.0 / control_frequency
        
        # RTDE接口
        self.rtde_c = None  # 控制接口
        self.rtde_r = None  # 接收接口
        self.connected = False
        
        # 控制参数
        self.running = False
        self.control_thread = None
        
        # 初始位姿
        self.home_pose = None
        self.current_pose = None
        
        # 导纳参数 - 可调节柔顺性
        self.admittance_params = {
            # 质量矩阵 (kg, kg·m²)
            'mass': np.diag([5.0, 5.0, 5.0, 0.5, 0.5, 0.5]),
            
            # 阻尼矩阵 (N·s/m, N·m·s/rad)
            'damping': np.diag([50.0, 50.0, 50.0, 5.0, 5.0, 5.0]),
            
            # 刚度矩阵 (N/m, N·m/rad) - 回复到初始位姿的力
            'stiffness': np.diag([200.0, 200.0, 200.0, 20.0, 20.0, 20.0]),
        }
        
        # 力传感器偏置（零点校准）
        self.force_bias = np.zeros(6)
        self.bias_samples = []
        self.bias_calibrated = False
        
        # 状态变量
        self.velocity = np.zeros(6)  # 当前速度 [vx,vy,vz,wx,wy,wz]
        self.force_filtered = np.zeros(6)  # 滤波后的力
        self.alpha_filter = 0.1  # 低通滤波系数
        
        # 安全限制
        self.max_velocity = np.array([0.5, 0.5, 0.5, 1.0, 1.0, 1.0])  # m/s, rad/s
        self.max_displacement = 0.2  # 最大位移 (m)
        self.force_threshold = 50.0  # 力阈值 (N)
        
    def connect(self):
        """连接机械臂"""
        if not RTDE_AVAILABLE:
            print("错误: ur-rtde库未安装")
            print("请运行: pip install ur-rtde")
            return False
        
        try:
            print(f"正在连接到UR5E: {self.robot_ip}...")
            
            # 连接接收接口
            self.rtde_r = rtde_receive.RTDEReceiveInterface(
                self.robot_ip, frequency=self.control_frequency
            )
            
            # 连接控制接口
            self.rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
            
            if self.rtde_r.isConnected() and self.rtde_c.isConnected():
                self.connected = True
                print(f"✓ 成功连接到UR5E")
                print(f"✓ 控制频率: {self.control_frequency}Hz")
                
                # 记录初始位姿
                self.home_pose = np.array(self.rtde_r.getActualTCPPose())
                self.current_pose = self.home_pose.copy()
                print(f"✓ 初始位姿: {self.home_pose}")
                
                return True
            else:
                print("✗ RTDE连接失败")
                return False
                
        except Exception as e:
            print(f"连接失败: {e}")
            return False
    
    def disconnect(self):
        """断开连接"""
        self.stop_control()
        
        if self.rtde_c:
            try:
                self.rtde_c.stopScript()
                self.rtde_c.disconnect()
            except:
                pass
        
        if self.rtde_r:
            try:
                self.rtde_r.disconnect()
            except:
                pass
        
        self.connected = False
        print("已断开连接")
    
    def calibrate_force_sensor(self, samples=100):
        """校准力传感器零点"""
        if not self.connected:
            print("请先连接机械臂")
            return False
        
        print(f"开始力传感器零点校准... (采集{samples}个样本)")
        print("请确保机械臂静止且末端没有接触任何物体")
        
        self.bias_samples = []
        
        for i in range(samples):
            force = np.array(self.rtde_r.getActualTCPForce())
            self.bias_samples.append(force)
            
            if i % 20 == 0:
                print(f"校准进度: {i+1}/{samples}")
            
            time.sleep(0.01)
        
        # 计算平均值作为偏置
        self.force_bias = np.mean(self.bias_samples, axis=0)
        self.bias_calibrated = True
        
        print(f"✓ 力传感器校准完成")
        print(f"✓ 零点偏置: {self.force_bias}")
        
        return True
    
    def get_compensated_force(self):
        """获取补偿后的力传感器数据"""
        if not self.connected:
            return None
        
        raw_force = np.array(self.rtde_r.getActualTCPForce())
        
        if self.bias_calibrated:
            compensated_force = raw_force - self.force_bias
        else:
            compensated_force = raw_force
        
        # 低通滤波
        self.force_filtered = (1 - self.alpha_filter) * self.force_filtered + \
                             self.alpha_filter * compensated_force
        
        return self.force_filtered
    
    def admittance_control_step(self):
        """单步导纳控制计算"""
        # 获取当前力
        force = self.get_compensated_force()
        if force is None:
            return
        
        # 获取当前位姿
        self.current_pose = np.array(self.rtde_r.getActualTCPPose())
        
        # 计算位姿误差（相对于初始位姿）
        pose_error = self.current_pose - self.home_pose
        
        # 导纳控制方程: M*ddx + D*dx + K*(x-x0) = F_ext
        # 求解: ddx = M^(-1) * (F_ext - D*dx - K*(x-x0))
        
        # 弹性恢复力（试图回到初始位姿）
        elastic_force = -self.admittance_params['stiffness'] @ pose_error
        
        # 阻尼力
        damping_force = -self.admittance_params['damping'] @ self.velocity
        
        # 总外力 = 测量力 + 弹性力 + 阻尼力
        total_force = force + elastic_force + damping_force
        
        # 计算期望加速度
        mass_inv = np.linalg.inv(self.admittance_params['mass'])
        acceleration = mass_inv @ total_force
        
        # 积分得到速度
        self.velocity += acceleration * self.dt
        
        # 速度限制
        self.velocity = np.clip(self.velocity, -self.max_velocity, self.max_velocity)
        
        # 安全检查：如果位移过大，停止
        displacement = np.linalg.norm(pose_error[:3])
        if displacement > self.max_displacement:
            print(f"警告: 位移过大 ({displacement:.3f}m)，停止控制")
            self.velocity *= 0.8  # 减速
        
        # 如果外力过大，限制速度
        force_magnitude = np.linalg.norm(force[:3])
        if force_magnitude > self.force_threshold:
            print(f"警告: 外力过大 ({force_magnitude:.1f}N)")
            self.velocity *= 0.5
        
        return self.velocity
    
    def control_loop(self):
        """控制循环"""
        print("导纳控制已启动")
        print("机械臂现在对外力有柔顺响应，无外力时会回到初始位姿")
        print("按 Ctrl+C 停止控制")
        
        loop_time = 0
        
        try:
            while self.running:
                loop_start = time.time()
                
                # 计算导纳控制
                velocity = self.admittance_control_step()
                
                if velocity is not None:
                    # 发送速度命令到机械臂
                    self.rtde_c.speedL(velocity.tolist(), acceleration=1.0, time=self.dt)
                
                # 每100个循环打印一次状态
                if loop_time % 100 == 0:
                    force = self.get_compensated_force()
                    pose_error = self.current_pose - self.home_pose
                    
                    print(f"时间: {loop_time*self.dt:.1f}s | "
                          f"力: [{force[0]:6.1f},{force[1]:6.1f},{force[2]:6.1f}]N | "
                          f"位移: [{pose_error[0]:6.3f},{pose_error[1]:6.3f},{pose_error[2]:6.3f}]m | "
                          f"速度: [{self.velocity[0]:6.3f},{self.velocity[1]:6.3f},{self.velocity[2]:6.3f}]m/s")
                
                loop_time += 1
                
                # 控制频率
                elapsed = time.time() - loop_start
                sleep_time = max(0, self.dt - elapsed)
                time.sleep(sleep_time)
                
        except Exception as e:
            print(f"控制循环错误: {e}")
        
        # 停止时让机械臂停止运动
        if self.connected:
            self.rtde_c.speedStop()
        
        print("导纳控制已停止")
    
    def start_control(self):
        """启动导纳控制"""
        if not self.connected:
            print("请先连接机械臂")
            return False
        
        if not self.bias_calibrated:
            print("请先校准力传感器")
            return False
        
        if self.running:
            print("控制器已在运行")
            return False
        
        self.running = True
        self.control_thread = threading.Thread(target=self.control_loop)
        self.control_thread.daemon = True
        self.control_thread.start()
        
        return True
    
    def stop_control(self):
        """停止导纳控制"""
        if self.running:
            self.running = False
            if self.control_thread:
                self.control_thread.join(timeout=2.0)
            
            # 停止机械臂运动
            if self.connected and self.rtde_c:
                try:
                    self.rtde_c.speedStop()
                except:
                    pass
    
    def set_admittance_params(self, mass=None, damping=None, stiffness=None):
        """设置导纳参数"""
        if mass is not None:
            self.admittance_params['mass'] = np.diag(mass)
        if damping is not None:
            self.admittance_params['damping'] = np.diag(damping)
        if stiffness is not None:
            self.admittance_params['stiffness'] = np.diag(stiffness)
        
        print("导纳参数已更新:")
        print(f"  质量: {np.diag(self.admittance_params['mass'])}")
        print(f"  阻尼: {np.diag(self.admittance_params['damping'])}")
        print(f"  刚度: {np.diag(self.admittance_params['stiffness'])}")


def signal_handler(sig, frame):
    """处理Ctrl+C信号"""
    print("\n正在安全停止...")
    global controller
    if 'controller' in globals():
        controller.stop_control()
        controller.disconnect()
    sys.exit(0)


def main():
    """主函数"""
    global controller
    
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    
    robot_ip = "192.168.3.4"
    
    # 创建控制器
    controller = AdmittanceController(robot_ip, control_frequency=125.0)
    
    try:
        # 连接机械臂
        if not controller.connect():
            return
        
        print("\n=== UR5E导纳力控制系统 ===")
        print("1. 校准力传感器")
        print("2. 设置导纳参数")
        print("3. 启动导纳控制")
        print("4. 退出")
        
        while True:
            choice = input("\n请选择操作 (1-4): ").strip()
            
            if choice == '1':
                controller.calibrate_force_sensor(samples=200)
            
            elif choice == '2':
                print("\n当前导纳参数:")
                print(f"质量: {np.diag(controller.admittance_params['mass'])}")
                print(f"阻尼: {np.diag(controller.admittance_params['damping'])}")
                print(f"刚度: {np.diag(controller.admittance_params['stiffness'])}")
                
                print("\n选择预设参数:")
                print("1. 柔顺模式 (低刚度)")
                print("2. 中等模式 (中等刚度)")
                print("3. 硬模式 (高刚度)")
                print("4. 自定义")
                
                param_choice = input("选择 (1-4): ").strip()
                
                if param_choice == '1':  # 柔顺模式
                    controller.set_admittance_params(
                        mass=[3.0, 3.0, 3.0, 0.3, 0.3, 0.3],
                        damping=[30.0, 30.0, 30.0, 3.0, 3.0, 3.0],
                        stiffness=[50.0, 50.0, 50.0, 5.0, 5.0, 5.0]
                    )
                elif param_choice == '2':  # 中等模式
                    controller.set_admittance_params(
                        mass=[5.0, 5.0, 5.0, 0.5, 0.5, 0.5],
                        damping=[50.0, 50.0, 50.0, 5.0, 5.0, 5.0],
                        stiffness=[200.0, 200.0, 200.0, 20.0, 20.0, 20.0]
                    )
                elif param_choice == '3':  # 硬模式
                    controller.set_admittance_params(
                        mass=[8.0, 8.0, 8.0, 0.8, 0.8, 0.8],
                        damping=[80.0, 80.0, 80.0, 8.0, 8.0, 8.0],
                        stiffness=[500.0, 500.0, 500.0, 50.0, 50.0, 50.0]
                    )
            
            elif choice == '3':
                if controller.start_control():
                    input("导纳控制运行中... 按回车键停止")
                    controller.stop_control()
            
            elif choice == '4':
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
        print("ur-rtde库未安装，无法使用导纳控制")
        print("请运行: pip install ur-rtde numpy")