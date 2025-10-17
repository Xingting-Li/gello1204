#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
UR5E力传感器专业校准工具
提供多种校准方法和验证功能
"""

try:
    import rtde_receive
    import rtde_control
    RTDE_AVAILABLE = True
except ImportError:
    RTDE_AVAILABLE = False

import numpy as np
import time
import json
import os
from datetime import datetime


class ForceSensorCalibrator:
    """力传感器校准器"""
    
    def __init__(self, robot_ip):
        self.robot_ip = robot_ip
        self.rtde_r = None
        self.rtde_c = None
        self.connected = False
        
        # 校准数据
        self.force_bias = np.zeros(6)
        self.bias_calibrated = False
        self.calibration_quality = 0.0
        
        # 校准历史
        self.calibration_history = []
        self.calibration_file = "force_calibration_data.json"
        
        # 滤波参数
        self.filter_alpha = 0.1
        self.force_filtered = np.zeros(6)
    
    def connect(self):
        """连接机械臂"""
        if not RTDE_AVAILABLE:
            print("❌ ur-rtde库未安装")
            return False
        
        try:
            print(f"🔗 连接中... {self.robot_ip}")
            
            self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
            self.rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
            
            if self.rtde_r.isConnected() and self.rtde_c.isConnected():
                self.connected = True
                print(f"✅ 连接成功")
                return True
            else:
                print("❌ 连接失败")
                return False
                
        except Exception as e:
            print(f"❌ 连接错误: {e}")
            return False
    
    def disconnect(self):
        """断开连接"""
        try:
            if self.rtde_r:
                self.rtde_r.disconnect()
            if self.rtde_c:
                self.rtde_c.disconnect()
        except:
            pass
        self.connected = False
        print("🔌 已断开连接")
    
    def check_robot_state(self):
        """检查机器人状态是否适合校准"""
        if not self.connected:
            return False, "机器人未连接"
        
        try:
            # 检查机器人模式
            robot_mode = self.rtde_r.getRobotMode()
            safety_mode = self.rtde_r.getSafetyMode()
            
            # 检查关节速度（应该静止）
            joint_velocities = np.array(self.rtde_r.getActualQd())
            max_velocity = np.max(np.abs(joint_velocities))
            
            if robot_mode != 7:  # 7 = RUNNING
                return False, f"机器人未处于运行状态 (模式: {robot_mode})"
            
            if max_velocity > 0.01:  # 0.01 rad/s
                return False, f"机器人运动中，最大关节速度: {max_velocity:.4f} rad/s"
            
            return True, "机器人状态正常"
            
        except Exception as e:
            return False, f"状态检查失败: {e}"
    
    def basic_calibration(self, samples=100, sample_rate=50):
        """基础校准方法"""
        print(f"\n📊 开始基础校准")
        print(f"📈 采样数量: {samples}, 采样率: {sample_rate}Hz")
        
        # 检查机器人状态
        state_ok, state_msg = self.check_robot_state()
        if not state_ok:
            print(f"❌ {state_msg}")
            return False
        
        print("✅ 机器人状态检查通过")
        print("⚠️  请确保:")
        print("   1. 机械臂完全静止")
        print("   2. 末端执行器没有接触任何物体")
        print("   3. 没有外力作用在机械臂上")
        
        input("✋ 确认准备就绪，按回车开始校准...")
        
        # 采集数据
        forces = []
        sample_interval = 1.0 / sample_rate
        
        print(f"🔄 正在采集数据...")
        start_time = time.time()
        
        for i in range(samples):
            loop_start = time.time()
            
            try:
                force = np.array(self.rtde_r.getActualTCPForce())
                forces.append(force)
                
                # 显示进度
                if (i + 1) % 20 == 0 or i == samples - 1:
                    progress = (i + 1) / samples * 100
                    print(f"   进度: {progress:5.1f}% ({i+1}/{samples})")
                
                # 控制采样率
                elapsed = time.time() - loop_start
                sleep_time = max(0, sample_interval - elapsed)
                time.sleep(sleep_time)
                
            except Exception as e:
                print(f"❌ 数据采集失败: {e}")
                return False
        
        total_time = time.time() - start_time
        actual_rate = samples / total_time
        
        # 计算校准结果
        forces_array = np.array(forces)
        self.force_bias = np.mean(forces_array, axis=0)
        force_std = np.std(forces_array, axis=0)
        
        # 评估校准质量
        self.calibration_quality = self._assess_calibration_quality(forces_array)
        
        self.bias_calibrated = True
        
        # 显示结果
        print(f"\n✅ 校准完成!")
        print(f"📊 实际采样率: {actual_rate:.1f}Hz")
        print(f"🎯 校准质量评分: {self.calibration_quality:.1f}/100")
        print(f"\n📋 校准结果:")
        
        labels = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']
        units = ['N', 'N', 'N', 'Nm', 'Nm', 'Nm']
        
        for i, (label, bias, std, unit) in enumerate(zip(labels, self.force_bias, force_std, units)):
            print(f"   {label}: {bias:8.3f} ± {std:6.3f} {unit}")
        
        # 保存校准数据
        self._save_calibration_data()
        
        return True
    
    def multi_pose_calibration(self, poses_count=4):
        """多位姿校准方法 - 更准确的校准"""
        print(f"\n🎯 开始多位姿校准")
        print(f"📊 将在 {poses_count} 个不同位姿下进行校准")
        
        all_calibrations = []
        
        for pose_idx in range(poses_count):
            print(f"\n📍 位姿 {pose_idx + 1}/{poses_count}")
            print("🤚 请手动将机械臂移动到不同位姿（示教模式）")
            print("   建议改变末端执行器的姿态角度")
            
            input("✋ 位姿调整完毕，按回车继续...")
            
            # 在当前位姿下校准
            temp_bias = np.zeros(6)
            forces = []
            
            for i in range(50):  # 每个位姿采集50个样本
                force = np.array(self.rtde_r.getActualTCPForce())
                forces.append(force)
                time.sleep(0.02)
            
            pose_bias = np.mean(forces, axis=0)
            all_calibrations.append(pose_bias)
            
            print(f"   位姿{pose_idx+1}校准完成: {pose_bias}")
        
        # 计算多位姿平均值
        self.force_bias = np.mean(all_calibrations, axis=0)
        calibration_std = np.std(all_calibrations, axis=0)
        
        self.bias_calibrated = True
        
        print(f"\n✅ 多位姿校准完成!")
        print(f"📋 最终校准结果 (多位姿平均):")
        
        labels = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']
        units = ['N', 'N', 'N', 'Nm', 'Nm', 'Nm']
        
        for i, (label, bias, std, unit) in enumerate(zip(labels, self.force_bias, calibration_std, units)):
            print(f"   {label}: {bias:8.3f} ± {std:6.3f} {unit}")
        
        # 保存校准数据
        self._save_calibration_data()
        
        return True
    
    def _assess_calibration_quality(self, forces_array):
        """评估校准质量"""
        # 计算标准差
        std_dev = np.std(forces_array, axis=0)
        
        # 标准差阈值 (N 和 Nm)
        std_thresholds = [0.1, 0.1, 0.1, 0.01, 0.01, 0.01]
        
        quality_scores = []
        for std, threshold in zip(std_dev, std_thresholds):
            if std <= threshold:
                score = 100
            elif std <= threshold * 2:
                score = 100 - (std - threshold) / threshold * 50
            else:
                score = max(0, 50 - (std - threshold * 2) / threshold * 25)
            quality_scores.append(score)
        
        return np.mean(quality_scores)
    
    def _save_calibration_data(self):
        """保存校准数据"""
        calibration_record = {
            'timestamp': datetime.now().isoformat(),
            'force_bias': self.force_bias.tolist(),
            'quality_score': self.calibration_quality,
            'robot_ip': self.robot_ip
        }
        
        # 读取历史记录
        try:
            if os.path.exists(self.calibration_file):
                with open(self.calibration_file, 'r') as f:
                    history = json.load(f)
            else:
                history = []
        except:
            history = []
        
        # 添加新记录
        history.append(calibration_record)
        
        # 保留最近20次记录
        if len(history) > 20:
            history = history[-20:]
        
        # 保存
        try:
            with open(self.calibration_file, 'w') as f:
                json.dump(history, f, indent=2)
            print(f"💾 校准数据已保存到 {self.calibration_file}")
        except Exception as e:
            print(f"⚠️  保存校准数据失败: {e}")
    
    def load_latest_calibration(self):
        """加载最新的校准数据"""
        try:
            if not os.path.exists(self.calibration_file):
                print("📁 未找到校准数据文件")
                return False
            
            with open(self.calibration_file, 'r') as f:
                history = json.load(f)
            
            if not history:
                print("📁 校准历史为空")
                return False
            
            latest = history[-1]
            self.force_bias = np.array(latest['force_bias'])
            self.calibration_quality = latest.get('quality_score', 0)
            self.bias_calibrated = True
            
            print(f"✅ 已加载最新校准数据")
            print(f"📅 校准时间: {latest['timestamp']}")
            print(f"🎯 质量评分: {self.calibration_quality:.1f}/100")
            
            return True
            
        except Exception as e:
            print(f"❌ 加载校准数据失败: {e}")
            return False
    
    def validate_calibration(self, duration=10):
        """验证校准效果"""
        if not self.bias_calibrated:
            print("❌ 请先进行校准")
            return False
        
        print(f"\n🔍 校准验证 - 持续{duration}秒")
        print("📊 观察补偿后的力数据是否接近零")
        print("🤚 可以轻微触碰末端执行器测试响应")
        print("-" * 60)
        print(f"{'时间':<8} | {'原始力(N/Nm)':<35} | {'补偿后力(N/Nm)':<35}")
        print("-" * 60)
        
        start_time = time.time()
        max_compensated = np.zeros(6)
        
        try:
            while time.time() - start_time < duration:
                # 获取原始数据
                raw_force = np.array(self.rtde_r.getActualTCPForce())
                
                # 应用补偿
                compensated_force = raw_force - self.force_bias
                
                # 更新最大值
                max_compensated = np.maximum(max_compensated, np.abs(compensated_force))
                
                # 显示数据
                elapsed = time.time() - start_time
                raw_str = " ".join([f"{f:6.1f}" for f in raw_force])
                comp_str = " ".join([f"{f:6.1f}" for f in compensated_force])
                
                print(f"{elapsed:6.1f}s | {raw_str} | {comp_str}", end='\r')
                
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n")
        
        print(f"\n📈 验证完成")
        print(f"📊 补偿后最大绝对值:")
        labels = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']
        units = ['N', 'N', 'N', 'Nm', 'Nm', 'Nm']
        
        for label, max_val, unit in zip(labels, max_compensated, units):
            print(f"   {label}: {max_val:6.2f} {unit}")
    
    def get_compensated_force(self):
        """获取补偿后的力数据"""
        if not self.connected:
            return None
        
        raw_force = np.array(self.rtde_r.getActualTCPForce())
        
        if self.bias_calibrated:
            compensated = raw_force - self.force_bias
        else:
            compensated = raw_force
        
        # 应用低通滤波
        self.force_filtered = (1 - self.filter_alpha) * self.force_filtered + \
                             self.filter_alpha * compensated
        
        return self.force_filtered
    
    def real_time_monitor(self, duration=30):
        """实时监控补偿后的力数据"""
        if not self.bias_calibrated:
            print("❌ 请先进行校准")
            return
        
        print(f"\n📡 实时监控 - {duration}秒")
        print("📊 显示补偿后的力传感器数据")
        print("-" * 50)
        print(f"{'时间':<8} | {'补偿后力(N/Nm)':<35}")
        print("-" * 50)
        
        start_time = time.time()
        
        try:
            while time.time() - start_time < duration:
                compensated_force = self.get_compensated_force()
                
                if compensated_force is not None:
                    elapsed = time.time() - start_time
                    force_str = " ".join([f"{f:6.1f}" for f in compensated_force])
                    print(f"{elapsed:6.1f}s | {force_str}")
                
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n监控已停止")


def main():
    """主函数"""
    robot_ip = "192.168.3.4"
    
    calibrator = ForceSensorCalibrator(robot_ip)
    
    try:
        if not calibrator.connect():
            return
        
        while True:
            print("\n" + "="*50)
            print("🔧 UR5E力传感器校准工具")
            print("="*50)
            print("1. 基础校准 (推荐)")
            print("2. 多位姿校准 (高精度)")
            print("3. 加载最新校准")
            print("4. 校准验证")
            print("5. 实时监控")
            print("6. 查看校准历史")
            print("7. 退出")
            
            choice = input("\n选择操作 (1-7): ").strip()
            
            if choice == '1':
                calibrator.basic_calibration()
            
            elif choice == '2':
                calibrator.multi_pose_calibration()
            
            elif choice == '3':
                calibrator.load_latest_calibration()
            
            elif choice == '4':
                calibrator.validate_calibration()
            
            elif choice == '5':
                duration = int(input("监控时长(秒，默认30): ") or "30")
                calibrator.real_time_monitor(duration)
            
            elif choice == '6':
                # 显示校准历史
                try:
                    if os.path.exists(calibrator.calibration_file):
                        with open(calibrator.calibration_file, 'r') as f:
                            history = json.load(f)
                        
                        print("\n📚 校准历史:")
                        for i, record in enumerate(history[-10:], 1):  # 显示最近10次
                            print(f"{i:2d}. {record['timestamp']} - 质量: {record.get('quality_score', 0):.1f}/100")
                    else:
                        print("📁 暂无校准历史")
                except Exception as e:
                    print(f"❌ 读取历史失败: {e}")
            
            elif choice == '7':
                break
            
            else:
                print("❌ 无效选择")
    
    except Exception as e:
        print(f"❌ 程序错误: {e}")
    
    finally:
        calibrator.disconnect()


if __name__ == "__main__":
    if RTDE_AVAILABLE:
        main()
    else:
        print("❌ ur-rtde库未安装")
        print("💡 请运行: pip install ur-rtde")