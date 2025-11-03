#!/usr/bin/env python3
"""
对比线性插值前后的action数据质量
"""
import sys
import numpy as np

def compare_datasets(old_dir='demo_data_test_48', new_dir='demo_data_test_49'):
    import zarr
    
    print('\n╔════════════════════════════════════════════════════════════════════════════╗')
    print('║                   Action数据质量对比: 最近邻 vs 线性插值                      ║')
    print('╚════════════════════════════════════════════════════════════════════════════╝\n')
    
    # 读取旧数据 (最近邻)
    try:
        rb_old = zarr.open(f'{old_dir}/replay_buffer.zarr', 'r')
        action_old = rb_old['data']['action'][:]
        episode_ends_old = rb_old['meta']['episode_ends'][:]
        action_ep0_old = action_old[:episode_ends_old[0]]
        has_old = True
    except:
        print(f'⚠️  找不到旧数据: {old_dir}')
        has_old = False
    
    # 读取新数据 (线性插值)
    try:
        rb_new = zarr.open(f'{new_dir}/replay_buffer.zarr', 'r')
        action_new = rb_new['data']['action'][:]
        episode_ends_new = rb_new['meta']['episode_ends'][:]
        action_ep0_new = action_new[:episode_ends_new[0]]
        has_new = True
    except:
        print(f'⚠️  找不到新数据: {new_dir}')
        has_new = False
    
    if not has_old or not has_new:
        print('\n请确保两个数据集都存在！')
        return
    
    dim_names = ['x', 'y', 'z', 'rx', 'ry', 'rz', 'gripper']
    thresholds = [0.05, 0.05, 0.05, 0.5, 0.5, 0.5, 0.3]
    
    print(f'数据集: {old_dir} ({len(action_ep0_old)} steps) vs {new_dir} ({len(action_ep0_new)} steps)\n')
    
    print('📊 跳变对比:')
    print('-' * 100)
    print(f'{"Dim":<10} {"旧-最大Δ":>12} {"旧-跳变数":>10} {"新-最大Δ":>12} {"新-跳变数":>10} {"改善率":>10}')
    print('-' * 100)
    
    total_old_jumps = 0
    total_new_jumps = 0
    
    for i in range(7):
        # 旧数据
        diff_old = np.abs(np.diff(action_ep0_old[:, i]))
        max_old = diff_old.max()
        jumps_old = len(np.where(diff_old > thresholds[i])[0])
        total_old_jumps += jumps_old
        
        # 新数据
        diff_new = np.abs(np.diff(action_ep0_new[:, i]))
        max_new = diff_new.max()
        jumps_new = len(np.where(diff_new > thresholds[i])[0])
        total_new_jumps += jumps_new
        
        # 改善率
        if jumps_old > 0:
            improvement = (1 - jumps_new / jumps_old) * 100
        else:
            improvement = 0
        
        # 判断改善状态
        if jumps_new == 0:
            status = '🎉'
        elif improvement > 80:
            status = '✅'
        elif improvement > 50:
            status = '⚠️'
        else:
            status = '❌'
        
        print(f'{dim_names[i]:<10} {max_old:12.4f} {jumps_old:10d} {max_new:12.4f} {jumps_new:10d} {improvement:9.1f}% {status}')
    
    print('-' * 100)
    print(f'{"总计":<10} {"":12} {total_old_jumps:10d} {"":12} {total_new_jumps:10d} {(1-total_new_jumps/total_old_jumps)*100:9.1f}%')
    print()
    
    # 总结
    if total_new_jumps == 0:
        print('🎉🎉🎉 完美！线性插值完全消除了所有跳变！')
    elif total_new_jumps < total_old_jumps * 0.1:
        print(f'✅✅ 优秀！跳变减少了 {(1-total_new_jumps/total_old_jumps)*100:.1f}%，数据质量大幅提升！')
    elif total_new_jumps < total_old_jumps * 0.5:
        print(f'✅ 良好！跳变减少了 {(1-total_new_jumps/total_old_jumps)*100:.1f}%，有明显改善。')
    else:
        print(f'⚠️  改善有限，跳变只减少了 {(1-total_new_jumps/total_old_jumps)*100:.1f}%，可能需要进一步调整。')
    
    print()

if __name__ == '__main__':
    if len(sys.argv) == 1:
        compare_datasets()
    elif len(sys.argv) == 3:
        compare_datasets(sys.argv[1], sys.argv[2])
    else:
        print('Usage:')
        print('  python compare_action_quality.py')
        print('  python compare_action_quality.py <old_dir> <new_dir>')
        sys.exit(1)
