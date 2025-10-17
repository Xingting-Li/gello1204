#!/usr/bin/env python3
"""
测试夹爪不同Modbus地址返回的值
找出哪个地址返回实际位置反馈
"""
import sys
import time
sys.path.append("utils/pyDHgripper")
from utils.pyDHgripper.pyDHgripper.AG95.Gripper import Gripper

def test_addresses():
    """测试所有可能的读取地址"""
    print("=== 测试夹爪Modbus地址 ===\n")
    
    # 初始化夹爪
    gripper = Gripper(port="/dev/ttyUSB0")
    time.sleep(0.5)
    
    print("设置速度和初始位置...")
    gripper.set_vel(50)
    time.sleep(0.1)
    gripper.set_pos(0)  # 先关闭
    time.sleep(2.0)
    
    print("\n测试地址 (0x02 0x00 到 0x02 0x0A):")
    print("地址\t\t值")
    print("-" * 40)
    
    # 测试地址 0x02 0x00 到 0x02 0x0A
    for low_addr in range(0x00, 0x0B):
        try:
            value = gripper.write_uart(
                modbus_high_addr=0x02,
                modbus_low_addr=low_addr,
                is_set=False
            )
            print(f"0x02 0x{low_addr:02X}\t{value}")
        except Exception as e:
            print(f"0x02 0x{low_addr:02X}\t错误: {e}")
    
    print("\n\n命令夹爪打开到1000...")
    gripper.set_pos(1000)
    time.sleep(0.5)  # 等待开始移动
    
    print("\n移动过程中读取不同地址:")
    print("地址\t\tt=0.0s\tt=0.5s\tt=1.0s\tt=1.5s\tt=2.0s")
    print("-" * 80)
    
    for low_addr in [0x02, 0x03, 0x04]:
        values = []
        for t in [0.0, 0.5, 1.0, 1.5, 2.0]:
            time.sleep(0.5 if t > 0 else 0)
            try:
                value = gripper.write_uart(
                    modbus_high_addr=0x02,
                    modbus_low_addr=low_addr,
                    is_set=False
                )
                values.append(str(value))
            except:
                values.append("ERR")
        
        print(f"0x02 0x{low_addr:02X}\t{chr(9).join(values)}")
    
    print("\n\n分析:")
    print("- 0x02 0x02: 如果值立即变为1000，这是目标位置")
    print("- 0x02 0x03/0x04: 如果值逐渐增加，这是实际位置反馈")

if __name__ == "__main__":
    test_addresses()
