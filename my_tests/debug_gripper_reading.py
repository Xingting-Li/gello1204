#!/usr/bin/env python3
"""
调试夹爪读取问题
检查read_pos()返回的是目标位置还是实际位置
"""
import sys
import time
sys.path.append("utils/pyDHgripper")
from utils.pyDHgripper.pyDHgripper.AG95.Gripper import Gripper

def test_gripper_reading():
    """测试夹爪读取"""
    print("=== 夹爪读取测试 ===\n")
    
    # 初始化夹爪
    gripper = Gripper(port="/dev/ttyUSB0")
    time.sleep(0.5)
    
    print("1. 设置夹爪速度为50")
    gripper.set_vel(50)
    time.sleep(0.1)
    
    # 读取当前位置
    print("\n2. 读取初始位置")
    pos1 = gripper.read_pos()
    print(f"   位置1: {pos1}")
    
    # 命令夹爪打开到1000
    print("\n3. 命令夹爪打开到1000")
    gripper.set_pos(1000)
    
    # 立即读取位置（看看是目标还是实际）
    print("\n4. 命令后立即读取位置（10次，间隔0.05秒）")
    for i in range(10):
        pos = gripper.read_pos()
        print(f"   t={i*0.05:.2f}s: {pos}")
        time.sleep(0.05)
    
    # 等待夹爪移动完成
    print("\n5. 等待2秒让夹爪移动完成")
    time.sleep(2.0)
    
    # 读取最终位置
    print("\n6. 读取最终位置")
    pos2 = gripper.read_pos()
    print(f"   位置2: {pos2}")
    
    # 命令夹爪关闭到0
    print("\n7. 命令夹爪关闭到0")
    gripper.set_pos(0)
    
    # 立即读取
    print("\n8. 命令后立即读取位置（10次，间隔0.05秒）")
    for i in range(10):
        pos = gripper.read_pos()
        print(f"   t={i*0.05:.2f}s: {pos}")
        time.sleep(0.05)
    
    print("\n=== 测试完成 ===")
    print("\n分析:")
    print("- 如果'命令后立即读取'的值等于目标值(1000或0)，说明read_pos()返回的是目标位置")
    print("- 如果'命令后立即读取'的值逐渐变化，说明read_pos()返回的是实际位置")

if __name__ == "__main__":
    test_gripper_reading()
