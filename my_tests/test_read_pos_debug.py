#!/usr/bin/env python3
"""
简单测试：打印read_pos()使用的地址
"""
import sys
import time
sys.path.append("utils/pyDHgripper")
from utils.pyDHgripper.pyDHgripper.AG95.Gripper import Gripper

def simple_test():
    print("=== 简单测试read_pos() ===\n")
    
    gripper = Gripper(port="/dev/ttyUSB0")
    time.sleep(0.5)
    
    print("测试1: 夹爪应该在当前位置")
    pos = gripper.read_pos(debug=True)
    print(f"返回值: {pos}\n")
    
    print("测试2: 命令打开到1000")
    gripper.set_pos(1000)
    time.sleep(0.1)
    
    print("\n立即读取位置（应该看到从哪个地址读的）:")
    pos = gripper.read_pos(debug=True)
    print(f"返回值: {pos}")
    
    print("\n如果立即返回1000，说明读的是目标位置(0x02 0x02)")
    print("如果返回接近初始值，说明读的是实际位置(0x02 0x03或0x04)")

if __name__ == "__main__":
    simple_test()
