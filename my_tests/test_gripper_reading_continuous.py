#!/usr/bin/env python3
"""
连续读取夹爪位置以验证数据
"""
import sys
import time
sys.path.append("utils/pyDHgripper")
from utils.pyDHgripper.pyDHgripper.AG95.Gripper import Gripper

def continuous_read():
    """连续读取夹爪位置"""
    print("=== 连续读取夹爪位置 ===\n")
    
    # 初始化夹爪
    gripper = Gripper(port="/dev/ttyUSB0")
    time.sleep(0.5)
    
    print("开始连续读取（按Ctrl+C停止）...")
    print("时间(s)\t位置\t变化")
    
    last_pos = None
    start_time = time.time()
    
    try:
        while True:
            pos = gripper.read_pos()
            elapsed = time.time() - start_time
            
            change = ""
            if last_pos is not None:
                diff = pos - last_pos
                if diff != 0:
                    change = f"({diff:+d})"
            
            print(f"{elapsed:.1f}\t{pos}\t{change}")
            last_pos = pos
            time.sleep(0.1)  # 10Hz采样
            
    except KeyboardInterrupt:
        print("\n\n停止读取")

if __name__ == "__main__":
    continuous_read()
