#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UR5E超高柔顺性导纳控制测试版本
专门用于测试极高敏感度的柔顺响应
"""

try:
    import rtde_control
    import rtde_receive
    RTDE_AVAILABLE = True
except ImportError:
    RTDE_AVAILABLE = False

import numpy as np
import time


def test_high_compliance():
    """测试超高柔顺性"""
    robot_ip = "192.168.3.4"
    
    if not RTDE_AVAILABLE:
        print("需要安装 ur-rtde 库")
        return
    
    try:
        print("连接机械臂...")
        rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)
        rtde_c = rtde_control.RTDEControlInterface(robot_ip)
        
        if not (rtde_r.isConnected() and rtde_c.isConnected()):
            print("连接失败")
            return
        
        print("✓ 连接成功")
        
        # 记录初始位姿
        home_pose = np.array(rtde_r.getActualTCPPose())
        print(f"初始位姿: {home_pose}")
        
        # 校准力传感器
        print("校准力传感器（3秒）...")
        forces = []
        for i in range(150):  # 3秒 * 50Hz
            force = np.array(rtde_r.getActualTCPForce())
            forces.append(force)
            time.sleep(0.02)
        
        force_bias = np.mean(forces, axis=0)
        print(f"✓ 力传感器校准完成: {force_bias}")
        
        # 超高柔顺性参数
        ULTRA_COMPLIANCE = {
            'force_scale': 0.012,      # 极高力响应
            'torque_scale': 0.1,       # 极高力矩响应  
            'return_scale': 0.3,       # 极弱回复力
            'damping': 0.2,            # 极低阻尼
            'max_vel': 0.8,            # 允许更高速度
            'max_displacement': 0.3    # 允许更大位移
        }
        
        print("\n🔥 启动超高柔顺模式 🔥")
        print("参数配置:")
        for key, value in ULTRA_COMPLIANCE.items():
            print(f"  {key}: {value}")
        
        print("\n⚠️  警告: 机械臂现在对最轻微的触碰都会有明显反应！")
        print("按回车开始，Ctrl+C停止...")
        input()
        
        start_time = time.time()
        
        while True:
            # 获取当前状态
            current_force = np.array(rtde_r.getActualTCPForce()) - force_bias
            current_pose = np.array(rtde_r.getActualTCPPose())
            
            # 位姿误差
            pose_error = current_pose - home_pose
            position_error = pose_error[:3]
            orientation_error = pose_error[3:]
            
            # 分离力和力矩
            external_force = current_force[:3]
            external_torque = current_force[3:]
            
            # 非线性响应 - 小力高增益
            force_mag = np.linalg.norm(external_force)
            if force_mag > 0:
                # 对小力给予极高增益
                nonlinear_gain = 1.0 + 5.0 / (1.0 + force_mag/1.0)
            else:
                nonlinear_gain = 1.0
            
            # 计算期望速度
            force_velocity = external_force * ULTRA_COMPLIANCE['force_scale'] * nonlinear_gain
            torque_velocity = external_torque * ULTRA_COMPLIANCE['torque_scale'] * nonlinear_gain
            
            # 极弱的回复力
            return_velocity_linear = -position_error * ULTRA_COMPLIANCE['return_scale']
            return_velocity_angular = -orientation_error * ULTRA_COMPLIANCE['return_scale']
            
            # 组合速度
            total_velocity = np.concatenate([
                force_velocity + return_velocity_linear,
                torque_velocity + return_velocity_angular
            ])
            
            # 极少的阻尼
            total_velocity *= (1.0 - ULTRA_COMPLIANCE['damping'] * 0.5)
            
            # 速度限制
            total_velocity[:3] = np.clip(total_velocity[:3], 
                                       -ULTRA_COMPLIANCE['max_vel'], 
                                       ULTRA_COMPLIANCE['max_vel'])
            total_velocity[3:] = np.clip(total_velocity[3:], 
                                       -ULTRA_COMPLIANCE['max_vel'], 
                                       ULTRA_COMPLIANCE['max_vel'])
            
            # 发送速度命令
            rtde_c.speedL(total_velocity.tolist(), acceleration=5.0, time=0.02)
            
            # 实时显示
            displacement = np.linalg.norm(position_error)
            print(f"时间: {time.time()-start_time:4.0f}s | "
                  f"力: [{current_force[0]:6.1f},{current_force[1]:6.1f},{current_force[2]:6.1f}]N | "
                  f"位移: {displacement:6.3f}m | "
                  f"增益: {nonlinear_gain:4.1f}x        ", end='\r')
            
            time.sleep(0.008)  # 125Hz
            
    except KeyboardInterrupt:
        print("\n\n停止控制")
        try:
            rtde_c.speedStop()
        except:
            pass
        
    except Exception as e:
        print(f"错误: {e}")
    
    finally:
        try:
            rtde_c.speedStop()
            rtde_c.disconnect()
            rtde_r.disconnect()
        except:
            pass
        print("已断开连接")


if __name__ == "__main__":
    test_high_compliance()