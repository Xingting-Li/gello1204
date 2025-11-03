#!/usr/bin/env python3
"""
检查action数据的平滑性 - 验证线性插值是否消除了跳变
"""
import sys
import zarr
import numpy as np

def check_action_smoothness(data_dir):
    print(f'\n=== 检查 {data_dir} 的 action 平滑性 ===\n')
    
    # 读取数据
    rb = zarr.open(f'{data_dir}/replay_buffer.zarr', 'r')
    action = rb['data']['action'][:]
    episode_ends = rb['meta']['episode_ends'][:]
    
    # 分析第一个episode
    action_ep0 = action[:episode_ends[0]]
    n_steps = len(action_ep0)
    
    print(f'Episode 0: {n_steps} steps\n')
    
    # 分析每个维度的变化
    print('📊 连续帧变化统计:')
    print('-' * 80)
    print(f'{"Dim":<10} {"Max Δ":>10} {"Mean Δ":>10} {"Std Δ":>10} {"Jumps":>8} {"Jump Rate":>12}')
    print('-' * 80)
    
    dim_names = ['x', 'y', 'z', 'rx', 'ry', 'rz', 'gripper']
    thresholds = [0.05, 0.05, 0.05, 0.5, 0.5, 0.5, 0.3]  # 跳变阈值
    
    total_jumps = 0
    for i in range(7):
        dim_name = dim_names[i]
        dim_data = action_ep0[:, i]
        diff = np.abs(np.diff(dim_data))
        
        max_diff = diff.max()
        mean_diff = diff.mean()
        std_diff = diff.std()
        
        # 检测跳变
        jumps = np.where(diff > thresholds[i])[0]
        n_jumps = len(jumps)
        jump_rate = n_jumps / len(diff) * 100
        total_jumps += n_jumps
        
        # 判断状态
        if n_jumps == 0:
            status = '✅ SMOOTH'
        elif jump_rate < 5:
            status = '⚠️  FEW JUMPS'
        else:
            status = '❌ MANY JUMPS'
        
        print(f'{dim_name:<10} {max_diff:10.4f} {mean_diff:10.4f} {std_diff:10.4f} {n_jumps:8d} {jump_rate:11.1f}%  {status}')
    
    print('-' * 80)
    print(f'Total jumps: {total_jumps}')
    print()
    
    # 总体评价
    if total_jumps == 0:
        print('🎉 完美！所有维度都没有跳变，数据非常平滑！')
    elif total_jumps < 10:
        print('✅ 很好！跳变很少，数据质量良好。')
    elif total_jumps < 50:
        print('⚠️  一般。有一些跳变，可能需要进一步优化。')
    else:
        print('❌ 数据有大量跳变，需要检查时间对齐逻辑。')
    
    # 显示前10个最大跳变
    print('\n📍 最大跳变位置 (Top 10):')
    all_diffs = []
    for i in range(7):
        diff = np.abs(np.diff(action_ep0[:, i]))
        for j, d in enumerate(diff):
            all_diffs.append((d / thresholds[i], dim_names[i], j, d))  # 归一化到阈值
    
    all_diffs.sort(reverse=True)
    for rank, (ratio, dim, step, diff_val) in enumerate(all_diffs[:10], 1):
        print(f'  {rank:2d}. Step {step:3d}->{step+1:3d}  {dim:8s}  Δ={diff_val:8.4f}  ({ratio:.1f}x threshold)')
    
    print()

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage: python check_action_smoothness.py <data_dir>')
        print('Example: python check_action_smoothness.py demo_data_test_49')
        sys.exit(1)
    
    check_action_smoothness(sys.argv[1])
