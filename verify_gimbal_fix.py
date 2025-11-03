#!/usr/bin/env python3
"""
验证万向锁修复效果

检查demo_data_test_34（修复前）和新采集数据（修复后）的EEF pose连续性
"""
import zarr
import numpy as np
import sys

def check_gimbal_lock(data_dir, description=""):
    """检查数据中是否存在万向锁跳变"""
    print(f"\n{'='*80}")
    print(f"检查数据目录: {data_dir} {description}")
    print(f"{'='*80}")
    
    try:
        # 读取replay_buffer数据
        replay_buffer = zarr.open(f'{data_dir}/replay_buffer.zarr', mode='r')
        
        # 检查data组
        data_group = replay_buffer['data']
        
        if 'robot_eef_pose' not in data_group:
            print("❌ 未找到robot_eef_pose数据")
            return
        
        eef_pose = data_group['robot_eef_pose'][:]
        print(f'✓ EEF Pose Shape: {eef_pose.shape}')
        
        # 判断是rotvec还是quaternion
        if eef_pose.shape[1] == 6:
            print('📊 格式: Position(3) + RotVec(3) - 6D轴角表示')
            rot_data = eef_pose[:, 3:6]
            is_quat = False
        elif eef_pose.shape[1] == 7:
            print('📊 格式: Position(3) + Quaternion(4) - 7D四元数表示')
            rot_data = eef_pose[:, 3:7]
            is_quat = True
        else:
            print(f'❌ 未知格式: {eef_pose.shape[1]}维')
            return
        
        # 计算旋转变化率
        rot_diff = np.diff(rot_data, axis=0)
        rot_diff_norm = np.linalg.norm(rot_diff, axis=1)
        
        print(f'\n⚖️ 旋转变化率统计:')
        print(f'  - 平均变化: {np.mean(rot_diff_norm):.4f}')
        print(f'  - 最大变化: {np.max(rot_diff_norm):.4f}')
        print(f'  - 标准差: {np.std(rot_diff_norm):.4f}')
        print(f'  - 95th百分位: {np.percentile(rot_diff_norm, 95):.4f}')
        print(f'  - 99th百分位: {np.percentile(rot_diff_norm, 99):.4f}')
        
        # 找出异常跳变
        # 对于6D rotvec: 正常变化应该<0.5 rad，万向锁跳变通常>2 rad
        # 对于7D quaternion: 正常变化应该<0.3
        threshold = 2.0 if not is_quat else 0.3
        large_jumps = np.where(rot_diff_norm > threshold)[0]
        
        if len(large_jumps) > 0:
            print(f'\n🚨 发现 {len(large_jumps)} 个异常跳变（>{threshold}）:')
            for idx in large_jumps[:10]:  # 显示前10个
                print(f'  Step {idx}->{idx+1}:')
                print(f'    Before: {rot_data[idx]}')
                print(f'    After:  {rot_data[idx+1]}')
                print(f'    Change: {rot_diff_norm[idx]:.4f}')
            if len(large_jumps) > 10:
                print(f'  ... 还有 {len(large_jumps) - 10} 个跳变未显示')
            return False
        else:
            print(f'\n✅ 没有发现异常跳变（所有变化<{threshold}）')
            # 再检查是否有接近阈值的变化
            near_threshold = np.where((rot_diff_norm > threshold * 0.5) & (rot_diff_norm <= threshold))[0]
            if len(near_threshold) > 0:
                print(f'⚠️  有 {len(near_threshold)} 个较大变化（>{threshold * 0.5}但<{threshold}）:')
                for idx in near_threshold[:3]:
                    print(f'  Step {idx}->{idx+1}: 变化 {rot_diff_norm[idx]:.4f}')
            return True
            
    except Exception as e:
        print(f'❌ 检查失败: {e}')
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    # 检查旧数据（修复前）
    old_ok = check_gimbal_lock('demo_data_test_34', '(修复前 - rotvec)')
    
    # 检查新数据（修复后）
    if len(sys.argv) > 1:
        new_dir = sys.argv[1]
        new_ok = check_gimbal_lock(new_dir, '(修复后 - quaternion)')
        
        print(f"\n{'='*80}")
        print("📊 对比结果:")
        print(f"{'='*80}")
        print(f"  旧数据 (demo_data_test_34): {'✅ 通过' if old_ok else '❌ 有万向锁'}")
        print(f"  新数据 ({new_dir}): {'✅ 通过' if new_ok else '❌ 有问题'}")
        
        if not old_ok and new_ok:
            print("\n🎉 万向锁问题已成功修复！")
        elif new_ok:
            print("\n✅ 数据质量良好！")
    else:
        print(f"\n用法: python verify_gimbal_fix.py <new_data_dir>")
        print(f"例如: python verify_gimbal_fix.py demo_data_test_35")
