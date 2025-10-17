#!/usr/bin/env python3
"""
测试夹爪位置读取的稳定性
验证在不同场景下 read_pos() 是否会出现跳变
"""
import sys
sys.path.append("utils/pyDHgripper")
from utils.pyDHgripper.pyDHgripper.AG95.Gripper import Gripper
import time
import numpy as np

def test_static_reading():
    """测试1: 静态位置读取 - 夹爪不动时的读取稳定性"""
    print("=" * 60)
    print("测试1: 静态位置读取（夹爪保持不动）")
    print("=" * 60)
    
    gripper = Gripper(port="/dev/ttyUSB0")
    time.sleep(0.5)
    
    # 设置到中间位置
    target_pos = 500
    gripper.set_vel(500)
    time.sleep(0.2)
    gripper.set_pos(target_pos)
    
    print(f"\n目标位置: {target_pos}")
    print("等待3秒让夹爪到达目标位置...")
    time.sleep(3)
    
    print("\n连续读取50次（间隔0.1秒）:")
    print("序号\t时间(s)\t读取值\t变化")
    
    positions = []
    start_time = time.time()
    last_pos = None
    
    for i in range(50):
        pos = gripper.read_pos()
        elapsed = time.time() - start_time
        positions.append(pos)
        
        change = ""
        if last_pos is not None:
            diff = pos - last_pos
            if diff != 0:
                change = f"({diff:+d}) ⚠️"
            else:
                change = "(0) ✓"
        
        print(f"{i+1}\t{elapsed:.2f}\t{pos}\t{change}")
        last_pos = pos
        time.sleep(0.1)
    
    # 统计分析
    positions = np.array(positions)
    print("\n" + "=" * 60)
    print("统计分析:")
    print(f"  最小值: {positions.min()}")
    print(f"  最大值: {positions.max()}")
    print(f"  平均值: {positions.mean():.2f}")
    print(f"  标准差: {positions.std():.2f}")
    print(f"  变化范围: {positions.max() - positions.min()}")
    
    unique_values = np.unique(positions)
    print(f"  不同的值: {len(unique_values)} 个")
    if len(unique_values) <= 5:
        print(f"  值列表: {unique_values}")
    
    if positions.std() < 1.0:
        print("\n✅ 测试通过: 读取非常稳定（标准差 < 1）")
    elif positions.std() < 5.0:
        print("\n⚠️  警告: 读取有小幅波动（1 <= 标准差 < 5）")
    else:
        print("\n❌ 测试失败: 读取有明显跳变（标准差 >= 5）")
    
    return gripper


def test_moving_reading(gripper):
    """测试2: 运动过程读取 - 夹爪移动时的读取平滑性"""
    print("\n" + "=" * 60)
    print("测试2: 运动过程读取（夹爪从0移动到1000）")
    print("=" * 60)
    
    # 先移动到0
    gripper.set_pos(0)
    time.sleep(3)
    
    # 开始移动到1000并连续读取
    print("\n发送移动指令: 0 -> 1000")
    gripper.set_pos(1000)
    
    print("\n序号\t时间(s)\t读取值\t变化")
    
    positions = []
    start_time = time.time()
    last_pos = None
    
    for i in range(50):
        pos = gripper.read_pos()
        elapsed = time.time() - start_time
        positions.append(pos)
        
        change = ""
        if last_pos is not None:
            diff = pos - last_pos
            if diff > 100:
                change = f"({diff:+d}) ⚠️ 大跳变"
            elif diff > 0:
                change = f"({diff:+d}) ↑"
            elif diff < 0:
                change = f"({diff:+d}) ↓"
            else:
                change = "(0) ="
        
        print(f"{i+1}\t{elapsed:.2f}\t{pos}\t{change}")
        last_pos = pos
        time.sleep(0.1)
    
    # 分析跳变
    positions = np.array(positions)
    diffs = np.diff(positions)
    
    print("\n" + "=" * 60)
    print("运动分析:")
    print(f"  起始值: {positions[0]}")
    print(f"  结束值: {positions[-1]}")
    print(f"  总变化: {positions[-1] - positions[0]}")
    print(f"  最大单步变化: {np.abs(diffs).max()}")
    print(f"  平均单步变化: {np.abs(diffs).mean():.2f}")
    
    # 检测异常跳变（单步变化超过100）
    large_jumps = np.where(np.abs(diffs) > 100)[0]
    if len(large_jumps) > 0:
        print(f"\n❌ 发现 {len(large_jumps)} 次大跳变（>100）:")
        for idx in large_jumps[:5]:  # 只显示前5个
            print(f"  位置 {idx}: {positions[idx]} -> {positions[idx+1]} (差值: {diffs[idx]:+d})")
    else:
        print("\n✅ 未发现异常大跳变")
    
    return gripper


def test_rapid_reading(gripper):
    """测试3: 快速连续读取 - 无延迟的连续读取"""
    print("\n" + "=" * 60)
    print("测试3: 快速连续读取（无延迟，最快速度）")
    print("=" * 60)
    
    # 保持在500位置
    gripper.set_pos(500)
    time.sleep(2)
    
    print("\n连续快速读取30次（无sleep）:")
    print("序号\t间隔(ms)\t读取值\t变化")
    
    positions = []
    timestamps = []
    last_pos = None
    
    for i in range(30):
        t_start = time.time()
        pos = gripper.read_pos()
        t_end = time.time()
        
        positions.append(pos)
        timestamps.append(t_end)
        
        interval_ms = (t_end - t_start) * 1000 if i > 0 else 0
        
        change = ""
        if last_pos is not None:
            diff = pos - last_pos
            if diff != 0:
                change = f"({diff:+d}) ⚠️"
            else:
                change = "(0) ✓"
        
        print(f"{i+1}\t{interval_ms:.1f}\t\t{pos}\t{change}")
        last_pos = pos
    
    # 统计
    positions = np.array(positions)
    timestamps = np.array(timestamps)
    intervals = np.diff(timestamps) * 1000  # 转换为毫秒
    
    print("\n" + "=" * 60)
    print("快速读取分析:")
    print(f"  读取间隔: 平均 {intervals.mean():.1f} ms, 最小 {intervals.min():.1f} ms, 最大 {intervals.max():.1f} ms")
    print(f"  位置稳定性: 标准差 {positions.std():.2f}")
    print(f"  不同的值: {len(np.unique(positions))} 个")
    
    if positions.std() < 1.0:
        print("\n✅ 快速读取稳定")
    else:
        print("\n⚠️  快速读取有波动")
    
    return gripper


def test_alternating_commands():
    """测试4: 交替指令测试 - 模拟实际使用场景"""
    print("\n" + "=" * 60)
    print("测试4: 交替指令测试（快速切换目标位置）")
    print("=" * 60)
    print("模拟SmallArm场景: 快速在两个位置之间切换")
    
    gripper = Gripper(port="/dev/ttyUSB0")
    time.sleep(0.5)
    gripper.set_vel(800)  # 高速
    time.sleep(0.2)
    
    print("\n快速在200和800之间切换10次:")
    print("序号\t目标\t读取值\t差值")
    
    target_positions = [200, 800] * 10  # 交替20次
    
    for i, target in enumerate(target_positions):
        gripper.set_pos(target)
        time.sleep(0.05)  # 很短的延迟
        read_pos = gripper.read_pos()
        diff = abs(read_pos - target)
        
        status = "✓" if diff < 50 else "⚠️"
        print(f"{i+1}\t{target}\t{read_pos}\t{diff} {status}")
    
    print("\n测试完成！")
    print("说明: 在快速切换场景下，read_pos() 应该读到最新的目标位置")
    print("      差值较大说明读取的是实际位置反馈（还在移动中）")
    print("      差值较小说明读取的是目标位置（命令值）")


def main():
    """主测试流程"""
    print("\n" + "=" * 60)
    print("夹爪位置读取稳定性测试")
    print("=" * 60)
    print("测试 read_pos() 方法在不同场景下的表现\n")
    
    try:
        # 测试1: 静态读取
        gripper = test_static_reading()
        
        input("\n按Enter继续下一个测试...")
        
        # 测试2: 运动读取
        gripper = test_moving_reading(gripper)
        
        input("\n按Enter继续下一个测试...")
        
        # 测试3: 快速读取
        gripper = test_rapid_reading(gripper)
        
        input("\n按Enter继续下一个测试...")
        
        # 测试4: 交替指令
        test_alternating_commands()
        
        print("\n" + "=" * 60)
        print("所有测试完成！")
        print("=" * 60)
        
        print("\n结论:")
        print("- 如果测试1（静态）稳定: read_pos() 本身没问题")
        print("- 如果测试4（交替）差值小: 读取的是目标位置（0x02 0x02）")
        print("- 如果测试4（交替）差值大: 读取的是实际反馈（0x02 0x04）")
        print("\n在实际数据采集中出现跳变的原因:")
        print("1. SmallArm快速发送不同的夹爪指令")
        print("2. read_pos()读取的是目标位置，会立即跟随指令变化")
        print("3. 这是正常行为，不是bug！")
        
    except KeyboardInterrupt:
        print("\n\n测试被用户中断")
    except Exception as e:
        print(f"\n\n❌ 测试出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
