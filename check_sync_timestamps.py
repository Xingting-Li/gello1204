#!/usr/bin/env python3
"""
检查60Hz TCP力数据和10Hz观测数据的时间同步性
验证它们是否同时开始和结束
"""
import zarr
import numpy as np
import sys
from pathlib import Path
from diffusion_policy.common.replay_buffer import ReplayBuffer

def check_sync_timestamps(data_dir):
    """检查60Hz和10Hz数据的时间戳同步性"""

    print('=' * 80)
    print(f'检查数据目录: {data_dir}')
    print('=' * 80)

    # 检查文件是否存在
    tcp_force_zarr_path = Path(data_dir) / 'tcp_force_data.zarr'
    replay_buffer_path = Path(data_dir) / 'replay_buffer.zarr'

    if not tcp_force_zarr_path.exists():
        print('❌ TCP力数据文件不存在:', tcp_force_zarr_path)
        return False

    if not replay_buffer_path.exists():
        print('❌ 主观测数据文件不存在:', replay_buffer_path)
        return False

    print('✓ 找到数据文件')
    print(f'  - TCP力数据: {tcp_force_zarr_path}')
    print(f'  - 主观测数据: {replay_buffer_path}')

    # 读取10Hz数据 (replay_buffer)
    print('\n📊 读取10Hz观测数据...')
    try:
        replay_buffer = ReplayBuffer.create_from_path(str(replay_buffer_path), mode='r')
        n_episodes_10hz = replay_buffer.n_episodes
        print(f'✓ 10Hz数据: {n_episodes_10hz} 个episodes')
    except Exception as e:
        print(f'❌ 读取10Hz数据失败: {e}')
        return False

    # 读取60Hz数据 (tcp_force_data.zarr)
    print('\n📊 读取60Hz TCP力数据...')
    try:
        tcp_force_store = zarr.open(str(tcp_force_zarr_path), mode='r')
        
        # 检查数据结构 - 可能是按episode分组的
        tcp_force_group = tcp_force_store['tcp_force']
        timestamp_group = tcp_force_store['timestamp']
        
        episode_keys = list(tcp_force_group.keys())
        n_episodes_60hz = len(episode_keys)
        
        print(f'✓ 60Hz数据: {n_episodes_60hz} 个episodes')
        
        # 收集所有数据用于统计
        all_timestamps_60hz = []
        all_forces_60hz = []
        
        for ep_key in episode_keys:
            ep_timestamps = timestamp_group[ep_key][:]
            ep_forces = tcp_force_group[ep_key][:]
            all_timestamps_60hz.extend(ep_timestamps)
            all_forces_60hz.extend(ep_forces)
        
        tcp_force_timestamps = np.array(all_timestamps_60hz)
        tcp_force_data = np.array(all_forces_60hz)
        
        # 计算episode_ends
        episode_ends_60hz = []
        current_end = 0
        for ep_key in episode_keys:
            ep_length = len(timestamp_group[ep_key])
            current_end += ep_length
            episode_ends_60hz.append(current_end)
        
        episode_ends_60hz = np.array(episode_ends_60hz)
        print(f'✓ 总样本数: {len(tcp_force_timestamps)}')

    except Exception as e:
        print(f'❌ 读取60Hz数据失败: {e}')
        import traceback
        traceback.print_exc()
        return False

    # 检查episode数量是否匹配
    if n_episodes_10hz != n_episodes_60hz:
        print(f'\n⚠ 警告: Episode数量不匹配!')
        print(f'  - 10Hz数据: {n_episodes_10hz} episodes')
        print(f'  - 60Hz数据: {n_episodes_60hz} episodes')
        n_episodes = min(n_episodes_10hz, n_episodes_60hz)
        print(f'  - 将检查前 {n_episodes} 个episodes')
    else:
        n_episodes = n_episodes_10hz
        print(f'\n✓ Episode数量匹配: {n_episodes} 个episodes')

    print('\n' + '=' * 80)
    print('时间戳同步性检查结果')
    print('=' * 80)

    # 检查每个episode的时间戳同步性
    sync_issues = []
    start_time_diffs = []
    end_time_diffs = []

    for ep_idx in range(n_episodes):
        print(f'\n🎯 Episode {ep_idx}:')
        print('-' * 40)

        # 获取10Hz数据
        try:
            ep_10hz = replay_buffer.get_episode(ep_idx)
            ts_10hz = ep_10hz['timestamp']
            start_time_10hz = ts_10hz[0]
            end_time_10hz = ts_10hz[-1]
            duration_10hz = end_time_10hz - start_time_10hz
            n_samples_10hz = len(ts_10hz)

            print('📈 10Hz观测数据:')
            print(f'  - 开始时间: {start_time_10hz:.3f} s')
            print(f'  - 结束时间: {end_time_10hz:.3f} s')
            print(f'  - 持续时间: {duration_10hz:.3f} s')
            print(f'  - 样本数量: {n_samples_10hz} (期望: ~{duration_10hz * 10:.0f})')

        except Exception as e:
            print(f'❌ 获取10Hz数据失败: {e}')
            continue

        # 获取60Hz数据
        try:
            if ep_idx == 0:
                start_idx_60hz = 0
            else:
                start_idx_60hz = episode_ends_60hz[ep_idx - 1]

            end_idx_60hz = episode_ends_60hz[ep_idx]
            ts_60hz = tcp_force_timestamps[start_idx_60hz:end_idx_60hz]
            force_60hz = tcp_force_data[start_idx_60hz:end_idx_60hz]

            if len(ts_60hz) == 0:
                print('❌ 60Hz数据为空')
                continue

            start_time_60hz = ts_60hz[0]
            end_time_60hz = ts_60hz[-1]
            duration_60hz = end_time_60hz - start_time_60hz
            n_samples_60hz = len(ts_60hz)

            print('🔧 60Hz TCP力数据:')
            print(f'  - 开始时间: {start_time_60hz:.3f} s')
            print(f'  - 结束时间: {end_time_60hz:.3f} s')
            print(f'  - 持续时间: {duration_60hz:.3f} s')
            print(f'  - 样本数量: {n_samples_60hz} (期望: ~{duration_60hz * 60:.0f})')

        except Exception as e:
            print(f'❌ 获取60Hz数据失败: {e}')
            continue

        # 计算时间差异
        start_diff = start_time_60hz - start_time_10hz
        end_diff = end_time_60hz - end_time_10hz
        duration_diff = duration_60hz - duration_10hz

        print('⚖️ 同步性分析:')
        print(f'  - 开始时间差: {start_diff:.3f} s (60Hz - 10Hz)')
        print(f'  - 结束时间差: {end_diff:.3f} s (60Hz - 10Hz)')
        print(f'  - 持续时间差: {duration_diff:.3f} s (60Hz - 10Hz)')

        # 收集统计数据
        start_time_diffs.append(start_diff)
        end_time_diffs.append(end_diff)

        # 检查同步性问题
        sync_ok = True
        issues = []

        # 开始时间差异阈值: 0.1秒 (考虑到10Hz的采样间隔是0.1s)
        if abs(start_diff) > 0.1:
            issues.append(f'开始时间差异过大 ({start_diff:.3f}s)')
            sync_ok = False

        # 结束时间差异阈值: 0.1秒
        if abs(end_diff) > 0.1:
            issues.append(f'结束时间差异过大 ({end_diff:.3f}s)')
            sync_ok = False

        # 持续时间差异阈值: 0.2秒 (考虑到可能的累积误差)
        if abs(duration_diff) > 0.2:
            issues.append(f'持续时间差异过大 ({duration_diff:.3f}s)')
            sync_ok = False

        if sync_ok:
            print('  ✅ 同步性良好')
        else:
            print('  ❌ 发现同步性问题:')
            for issue in issues:
                print(f'     - {issue}')
            sync_issues.append((ep_idx, issues))

    # 总体统计
    print('\n' + '=' * 80)
    print('总体统计')
    print('=' * 80)

    if start_time_diffs and end_time_diffs:
        print('📊 开始时间差异统计:')
        print(f'  - 平均值: {np.mean(start_time_diffs):.3f} s')
        print(f'  - 标准差: {np.std(start_time_diffs):.3f} s')
        print(f'  - 最小值: {np.min(start_time_diffs):.3f} s')
        print(f'  - 最大值: {np.max(start_time_diffs):.3f} s')

        print('📊 结束时间差异统计:')
        print(f'  - 平均值: {np.mean(end_time_diffs):.3f} s')
        print(f'  - 标准差: {np.std(end_time_diffs):.3f} s')
        print(f'  - 最小值: {np.min(end_time_diffs):.3f} s')
        print(f'  - 最大值: {np.max(end_time_diffs):.3f} s')

    # 同步性总结
    if not sync_issues:
        print('\n✅ 所有episodes的时间戳同步性良好!')
        return True
    else:
        print(f'\n⚠️ 发现 {len(sync_issues)} 个episodes存在同步性问题:')
        for ep_idx, issues in sync_issues:
            print(f'  - Episode {ep_idx}: {", ".join(issues)}')
        return False

def main():
    if len(sys.argv) < 2:
        print("用法: python check_sync_timestamps.py <数据目录>")
        print("示例: python check_sync_timestamps.py demo_data_train")
        print("       python check_sync_timestamps.py demo_data_test_26")
        sys.exit(1)

    data_dir = sys.argv[1]
    success = check_sync_timestamps(data_dir)

    if success:
        print('\n🎉 检查完成 - 数据同步性良好!')
    else:
        print('\n⚠️ 检查完成 - 发现同步性问题，请检查数据记录逻辑!')

    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())