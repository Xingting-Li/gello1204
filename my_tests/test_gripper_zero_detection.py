#!/usr/bin/env python3
"""
专门检测夹爪零值出现的时刻和原因
"""

import time
import numpy as np
from utils.pyDHgripper.pyDHgripper.AG95 import Gripper
import threading
from collections import deque

def test_zero_detection():
    """实时显示每次读取，标记零值"""
    print("\n" + "="*70)
    print("🔍 零值检测测试 - 实时显示每次读取")
    print("="*70)
    
    try:
        gripper = Gripper(port='/dev/ttyUSB1')
        print("✅ 夹爪初始化成功")
        
        # 初始化
        print("\n🔄 初始化串口...")
        for i in range(3):
            gripper.ser.flush()
            _ = gripper.read_pos()
            time.sleep(0.15)
        print("✅ 串口初始化完成")
        
        # 测试序列：移动夹爪，观察零值何时出现
        print("\n📋 测试计划：")
        print("  1. 完全打开 (1000)")
        print("  2. 完全关闭 (0)")
        print("  3. 中间位置 (500)")
        print("  4. 再次关闭 (0)")
        print("\n" + "="*70)
        
        test_commands = [
            (2, 1000, "完全打开"),
            (7, 0, "完全关闭"),
            (12, 500, "中间位置"),
            (17, 0, "再次关闭")
        ]
        
        start_time = time.time()
        next_cmd_idx = 0
        sample_count = 0
        zero_count = 0
        zero_timestamps = []
        
        print("\n开始监控 (20秒)，实时显示每次读取：\n")
        
        while time.time() - start_time < 20:
            elapsed = time.time() - start_time
            
            # 检查是否需要发送命令
            if next_cmd_idx < len(test_commands):
                cmd_time, cmd_pos, cmd_desc = test_commands[next_cmd_idx]
                if elapsed >= cmd_time:
                    print(f"\n⏰ [{elapsed:.1f}s] >>> 🎯 发送命令: {cmd_desc} ({cmd_pos}) <<<\n")
                    gripper.set_pos(int(cmd_pos))
                    next_cmd_idx += 1
            
            # 读取位置
            pos = gripper.read_pos()
            sample_count += 1
            
            # 检测零值
            if pos == 0:
                zero_count += 1
                zero_timestamps.append(elapsed)
                # 零值用红色标记
                print(f"🔴 [{elapsed:.2f}s] Sample #{sample_count}: {pos} ❌ ZERO!")
            elif pos is None:
                print(f"⚠️  [{elapsed:.2f}s] Sample #{sample_count}: None")
            elif pos < 0 or pos > 1000:
                print(f"⚠️  [{elapsed:.2f}s] Sample #{sample_count}: {pos} (超范围)")
            else:
                # 正常值
                print(f"✅ [{elapsed:.2f}s] Sample #{sample_count}: {pos}")
            
            time.sleep(0.1)  # 10Hz
        
        # 分析结果
        print("\n" + "="*70)
        print("📊 零值分析")
        print("="*70)
        print(f"总样本数: {sample_count}")
        print(f"零值数量: {zero_count} ({zero_count/sample_count*100:.1f}%)")
        
        if zero_count > 0:
            print(f"\n🔍 零值出现的时刻:")
            for i, ts in enumerate(zero_timestamps, 1):
                print(f"  {i}. {ts:.2f}s")
            
            # 分析零值出现的上下文
            print(f"\n💡 零值出现的模式分析:")
            
            # 检查是否在命令附近出现
            cmd_times = [cmd[0] for cmd in test_commands]
            cmd_zero_target = [cmd[0] for cmd in test_commands if cmd[1] == 0]
            
            near_cmd = 0
            near_zero_cmd = 0
            for ts in zero_timestamps:
                # 检查是否在命令发送后1秒内
                for ct in cmd_times:
                    if ct <= ts <= ct + 1.0:
                        near_cmd += 1
                        break
                
                # 检查是否在"关闭到0"命令附近
                for ct in cmd_zero_target:
                    if ct <= ts <= ct + 5.0:  # 5秒窗口
                        near_zero_cmd += 1
                        break
            
            print(f"  - 在任意命令发送后1秒内出现: {near_cmd}/{zero_count}")
            print(f"  - 在'关闭到0'命令后5秒内出现: {near_zero_cmd}/{zero_count}")
            print(f"  - 其他时刻出现: {zero_count - near_cmd}/{zero_count}")
            
            if near_zero_cmd == zero_count:
                print(f"\n✅ 结论: 所有零值都出现在'关闭到0'命令附近，这是正常的！")
            elif near_cmd > zero_count * 0.7:
                print(f"\n⚠️  结论: 大部分零值在移动期间出现，可能是串口噪声")
            else:
                print(f"\n❌ 结论: 零值随机出现，可能是硬件或通信问题")
        else:
            print(f"\n✅ 没有检测到零值！")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "="*70)
    print("🔧 夹爪零值检测工具")
    print("="*70)
    print("\n本工具将:")
    print("  - 实时显示每次读取的值")
    print("  - 用🔴标记零值出现的时刻")
    print("  - 分析零值出现的模式")
    print("  - 判断零值是否合理（夹爪真的在关闭）")
    
    input("\n按回车键开始测试...")
    
    success = test_zero_detection()
    
    if success:
        print("\n" + "="*70)
        print("💡 如何解读结果:")
        print("="*70)
        print("1. 如果零值只在'关闭到0'命令附近出现:")
        print("   ✅ 这是正常的！夹爪真的在关闭位置")
        print("\n2. 如果零值在移动期间（命令发送后1秒内）出现:")
        print("   ⚠️  这是瞬时噪声，需要滤波处理")
        print("\n3. 如果零值随机出现（与命令无关）:")
        print("   ❌ 可能是串口通信问题或硬件故障")
        print("="*70)


if __name__ == "__main__":
    main()
