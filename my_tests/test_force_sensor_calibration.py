#!/usr/bin/env python3
"""
测试力传感器校准功能
读取校准前后的力传感器数据
"""

import time
import rtde_control
import rtde_receive

def test_force_sensor_calibration(robot_ip="192.168.3.4"):
    print("=" * 60)
    print("力传感器校准测试")
    print("=" * 60)
    
    # 连接机器人
    print(f"\n连接到机器人: {robot_ip}")
    rtde_c = rtde_control.RTDEControlInterface(robot_ip)
    rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)
    
    # 读取校准前的力数据
    print("\n校准前的力/力矩数据:")
    for i in range(5):
        tcp_force = rtde_r.getActualTCPForce()
        print(f"  读取 {i+1}: Fx={tcp_force[0]:7.3f}, Fy={tcp_force[1]:7.3f}, Fz={tcp_force[2]:7.3f}, "
              f"Mx={tcp_force[3]:7.3f}, My={tcp_force[4]:7.3f}, Mz={tcp_force[5]:7.3f}")
        time.sleep(0.2)
    
    # 校准力传感器
    print("\n正在校准力传感器...")
    print("⚠️  请确保机械臂处于自由状态，没有外力作用")
    time.sleep(2.0)
    
    success = rtde_c.zeroFtSensor()
    if success:
        print("✓ 力传感器校准成功！")
    else:
        print("✗ 力传感器校准失败")
        return
    
    time.sleep(0.5)
    
    # 读取校准后的力数据
    print("\n校准后的力/力矩数据:")
    for i in range(5):
        tcp_force = rtde_r.getActualTCPForce()
        print(f"  读取 {i+1}: Fx={tcp_force[0]:7.3f}, Fy={tcp_force[1]:7.3f}, Fz={tcp_force[2]:7.3f}, "
              f"Mx={tcp_force[3]:7.3f}, My={tcp_force[4]:7.3f}, Mz={tcp_force[5]:7.3f}")
        time.sleep(0.2)
    
    # 断开连接
    rtde_c.disconnect()
    rtde_r.disconnect()
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        robot_ip = sys.argv[1]
    else:
        robot_ip = "192.168.3.4"
    
    test_force_sensor_calibration(robot_ip)
