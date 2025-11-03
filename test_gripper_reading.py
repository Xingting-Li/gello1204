#!/usr/bin/env python3
"""
独立测试夹爪读取功能
用于诊断夹爪保存数据中出现大量0值的问题
"""

import time
import numpy as np
from utils.pyDHgripper.pyDHgripper.AG95 import Gripper
import threading
from collections import deque

def test_basic_reading():
    """测试基本读取功能"""
    print("\n" + "="*70)
    print("📋 测试1: 基本读取功能")
    print("="*70)
    
    try:
        gripper = Gripper(port='/dev/ttyUSB1')
        print("✅ 夹爪初始化成功")
        
        print("\n正在读取10次，观察返回值...")
        for i in range(10):
            pos = gripper.read_pos()
            print(f"  读取 #{i+1}: {pos}")
            time.sleep(0.15)  # 避免读取过快
        
        print("\n✅ 基本读取测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 基本读取测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_continuous_reading(duration=30):
    """测试持续读取30秒"""
    print("\n" + "="*70)
    print(f"📋 测试2: 持续读取 {duration} 秒")
    print("="*70)
    
    try:
        gripper = Gripper(port='/dev/ttyUSB1')
        print("✅ 夹爪初始化成功")
        
        # 初始化：清空缓冲区
        print("\n🔄 初始化串口...")
        for i in range(3):
            gripper.ser.flush()
            _ = gripper.read_pos()
            time.sleep(0.15)
        print("✅ 串口初始化完成")
        
        readings = []
        start_time = time.time()
        sample_count = 0
        none_count = 0
        out_of_range_count = 0
        
        print(f"\n开始采样 {duration} 秒 (目标: 10Hz)...")
        print("提示：手动移动夹爪，观察读数变化")
        
        while time.time() - start_time < duration:
            timestamp = time.time()
            pos = gripper.read_pos()
            
            readings.append({
                'timestamp': timestamp,
                'position': pos,
                'valid': pos is not None and 0 <= pos <= 1000
            })
            
            sample_count += 1
            
            # 统计异常
            if pos is None:
                none_count += 1
            elif pos < 0 or pos > 1000:
                out_of_range_count += 1
            
            # 每秒打印一次
            if sample_count % 10 == 0:
                elapsed = time.time() - start_time
                valid_count = sum(1 for r in readings if r['valid'])
                print(f"  [{elapsed:.1f}s] 样本: {sample_count}, "
                      f"有效: {valid_count}, "
                      f"None: {none_count}, "
                      f"超范围: {out_of_range_count}, "
                      f"最新值: {pos}")
            
            time.sleep(0.1)  # 10Hz
        
        # 分析结果
        print("\n" + "="*70)
        print("📊 分析结果")
        print("="*70)
        
        valid_readings = [r for r in readings if r['valid']]
        positions = [r['position'] for r in valid_readings]
        
        print(f"\n总样本数: {len(readings)}")
        print(f"有效样本: {len(valid_readings)} ({len(valid_readings)/len(readings)*100:.1f}%)")
        print(f"None 数量: {none_count} ({none_count/len(readings)*100:.1f}%)")
        print(f"超范围数量: {out_of_range_count} ({out_of_range_count/len(readings)*100:.1f}%)")
        
        if positions:
            print(f"\n有效读数统计:")
            print(f"  最小值: {min(positions):.1f}")
            print(f"  最大值: {max(positions):.1f}")
            print(f"  平均值: {np.mean(positions):.1f}")
            print(f"  标准差: {np.std(positions):.1f}")
            
            # 检查是否有很多0值
            zero_count = sum(1 for p in positions if p == 0)
            print(f"\n⚠️  零值数量: {zero_count} ({zero_count/len(positions)*100:.1f}%)")
            
            if zero_count > len(positions) * 0.5:
                print("❌ 警告: 超过50%的读数为0，可能存在问题！")
            elif zero_count > len(positions) * 0.1:
                print("⚠️  注意: 超过10%的读数为0，需要检查")
            else:
                print("✅ 零值比例正常")
        
        # 显示前20个读数
        print("\n前20个读数:")
        for i, r in enumerate(readings[:20]):
            status = "✅" if r['valid'] else "❌"
            print(f"  {status} #{i+1}: {r['position']}")
        
        print("\n✅ 持续读取测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 持续读取测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_with_commands(duration=20):
    """测试3: 发送命令并读取位置"""
    print("\n" + "="*70)
    print(f"📋 测试3: 命令控制测试 {duration} 秒")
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
        
        # 读取初始位置
        initial_pos = gripper.read_pos()
        print(f"\n初始位置: {initial_pos}")
        
        # 测试序列: 打开 -> 关闭 -> 中间 -> 初始
        test_positions = [
            (1000, "完全打开"),
            (0, "完全关闭"),
            (500, "中间位置"),
            (initial_pos if initial_pos else 500, "返回初始")
        ]
        
        for target_pos, description in test_positions:
            print(f"\n🎯 目标: {description} ({target_pos})")
            
            # 发送命令
            gripper.set_pos(int(target_pos))
            print(f"  ✅ 命令已发送: {target_pos}")
            
            # 等待并监控位置变化
            print(f"  监控位置变化 (5秒)...")
            start_time = time.time()
            positions = []
            
            while time.time() - start_time < 5:
                pos = gripper.read_pos()
                timestamp = time.time() - start_time
                positions.append(pos)
                
                # 每0.5秒打印一次
                if len(positions) % 5 == 0:
                    print(f"    [{timestamp:.1f}s] 当前位置: {pos}")
                
                time.sleep(0.1)
            
            # 分析这段时间的读数
            valid_pos = [p for p in positions if p is not None]
            if valid_pos:
                final_pos = valid_pos[-1]
                error = abs(final_pos - target_pos)
                print(f"  📊 最终位置: {final_pos} (误差: {error:.1f})")
                
                zero_count = sum(1 for p in valid_pos if p == 0)
                if zero_count > 0:
                    print(f"  ⚠️  期间出现 {zero_count} 个零值")
            else:
                print(f"  ❌ 没有读取到有效位置！")
        
        print("\n✅ 命令控制测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 命令控制测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_monitor_thread_simulation():
    """测试4: 模拟后台监控线程（类似真实环境）"""
    print("\n" + "="*70)
    print("📋 测试4: 后台监控线程模拟")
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
        
        # 创建历史记录（模拟真实环境）
        gripper_history = deque(maxlen=1000)
        gripper_lock = threading.Lock()
        stop_event = threading.Event()
        
        # 统计变量
        stats = {
            'sample_count': 0,
            'none_count': 0,
            'zero_count': 0,
            'out_of_range_count': 0,
            'last_valid_pos': 500
        }
        
        def monitor_loop():
            """后台监控线程"""
            last_valid_pos = 500
            
            while not stop_event.is_set():
                try:
                    pos = gripper.read_pos()
                    timestamp = time.time()
                    
                    stats['sample_count'] += 1
                    
                    # 模拟真实环境的处理逻辑
                    if pos is None:
                        stats['none_count'] += 1
                        pos = last_valid_pos
                    elif pos < -100 or pos > 1100:
                        stats['out_of_range_count'] += 1
                        pos = last_valid_pos
                    elif pos < 0:
                        pos = 0
                    elif pos > 1000:
                        pos = 1000
                    
                    # 统计零值
                    if pos == 0:
                        stats['zero_count'] += 1
                    
                    # 保存到历史
                    with gripper_lock:
                        gripper_history.append({
                            'timestamp': timestamp,
                            'position': pos
                        })
                    
                    # 更新last_valid_pos
                    if 0 <= pos <= 1000:
                        last_valid_pos = pos
                        stats['last_valid_pos'] = pos
                    
                except Exception as e:
                    print(f"  ⚠️  监控线程错误: {e}")
                
                time.sleep(0.1)  # 10Hz
        
        # 启动监控线程
        monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
        monitor_thread.start()
        print("\n✅ 后台监控线程已启动")
        
        # 运行30秒，期间发送一些命令
        print("\n运行30秒，期间会发送控制命令...")
        test_commands = [
            (5, 800, "打开到800"),
            (10, 200, "关闭到200"),
            (15, 500, "中间位置"),
            (20, 1000, "完全打开"),
            (25, 0, "完全关闭")
        ]
        
        start_time = time.time()
        next_cmd_idx = 0
        
        while time.time() - start_time < 30:
            elapsed = time.time() - start_time
            
            # 检查是否需要发送命令
            if next_cmd_idx < len(test_commands):
                cmd_time, cmd_pos, cmd_desc = test_commands[next_cmd_idx]
                if elapsed >= cmd_time:
                    print(f"\n[{elapsed:.1f}s] 🎯 发送命令: {cmd_desc} ({cmd_pos})")
                    gripper.set_pos(int(cmd_pos))
                    next_cmd_idx += 1
            
            # 每5秒打印统计
            if int(elapsed) % 5 == 0 and int(elapsed) > 0:
                with gripper_lock:
                    history_size = len(gripper_history)
                    if history_size > 0:
                        recent_positions = [h['position'] for h in list(gripper_history)[-10:]]
                        current_pos = gripper_history[-1]['position']
                
                print(f"\n[{elapsed:.1f}s] 📊 统计:")
                print(f"  样本数: {stats['sample_count']}")
                print(f"  None: {stats['none_count']}")
                print(f"  超范围: {stats['out_of_range_count']}")
                print(f"  零值: {stats['zero_count']} ({stats['zero_count']/max(stats['sample_count'],1)*100:.1f}%)")
                print(f"  历史大小: {history_size}")
                print(f"  当前位置: {current_pos}")
                print(f"  最近10个: {recent_positions}")
            
            time.sleep(1)
        
        # 停止线程
        stop_event.set()
        monitor_thread.join(timeout=2)
        
        # 最终统计
        print("\n" + "="*70)
        print("📊 最终统计")
        print("="*70)
        print(f"总样本数: {stats['sample_count']}")
        print(f"None 数量: {stats['none_count']} ({stats['none_count']/stats['sample_count']*100:.1f}%)")
        print(f"超范围数量: {stats['out_of_range_count']} ({stats['out_of_range_count']/stats['sample_count']*100:.1f}%)")
        print(f"零值数量: {stats['zero_count']} ({stats['zero_count']/stats['sample_count']*100:.1f}%)")
        
        with gripper_lock:
            positions = [h['position'] for h in gripper_history]
            if positions:
                print(f"\n位置统计:")
                print(f"  最小值: {min(positions):.1f}")
                print(f"  最大值: {max(positions):.1f}")
                print(f"  平均值: {np.mean(positions):.1f}")
                print(f"  标准差: {np.std(positions):.1f}")
        
        # 警告
        if stats['zero_count'] > stats['sample_count'] * 0.3:
            print(f"\n❌ 警告: 零值比例过高 ({stats['zero_count']/stats['sample_count']*100:.1f}%)！")
            print("   可能原因:")
            print("   1. 夹爪实际位置就是0（完全关闭）")
            print("   2. 串口通信问题")
            print("   3. 初始化时的fallback值没有正确更新")
        else:
            print(f"\n✅ 零值比例正常")
        
        print("\n✅ 后台监控模拟测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 后台监控模拟测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "="*70)
    print("🔧 夹爪读取诊断工具")
    print("="*70)
    print("\n本工具将运行4个测试:")
    print("  1. 基本读取功能测试")
    print("  2. 持续读取30秒测试")
    print("  3. 命令控制测试")
    print("  4. 后台监控线程模拟测试")
    print("\n请确保:")
    print("  - 夹爪已连接到 /dev/ttyUSB1")
    print("  - 没有其他程序在使用夹爪")
    print("  - 夹爪处于正常工作状态")
    
    input("\n按回车键开始测试...")
    
    # 运行测试
    results = []
    
    # 测试1: 基本读取
    results.append(("基本读取", test_basic_reading()))
    
    # 测试2: 持续读取
    results.append(("持续读取", test_continuous_reading(duration=30)))
    
    # 测试3: 命令控制
    results.append(("命令控制", test_with_commands(duration=20)))
    
    # 测试4: 后台监控模拟
    results.append(("后台监控", test_monitor_thread_simulation()))
    
    # 总结
    print("\n" + "="*70)
    print("📋 测试总结")
    print("="*70)
    for name, success in results:
        status = "✅ 通过" if success else "❌ 失败"
        print(f"  {status} - {name}")
    
    all_passed = all(r[1] for r in results)
    if all_passed:
        print("\n🎉 所有测试通过！")
    else:
        print("\n⚠️  部分测试失败，请检查输出信息")
    
    print("\n" + "="*70)
    print("💡 诊断建议:")
    print("="*70)
    print("1. 如果读数经常为None或超范围:")
    print("   - 检查串口连接")
    print("   - 检查夹爪电源")
    print("   - 尝试重启夹爪")
    print("\n2. 如果零值比例很高但夹爪不是关闭状态:")
    print("   - 检查 last_valid_pos 初始化（应该读取真实位置）")
    print("   - 检查 fallback 逻辑是否过早触发")
    print("\n3. 如果读数跳变:")
    print("   - 增加串口初始化时的flush次数")
    print("   - 增加读取间隔时间")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
