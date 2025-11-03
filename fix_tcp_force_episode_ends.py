#!/usr/bin/env python3
"""
修复TCP force数据的episode_ends，使其与主数据保持一致
"""
import sys
import zarr
import numpy as np
from pathlib import Path

def fix_tcp_force_episode_ends(data_dir):
    """修复TCP force数据的episode_ends"""
    data_dir = Path(data_dir)

    # 检查主数据的episode_ends
    replay_path = data_dir / 'replay_buffer.zarr'
    if not replay_path.exists():
        print(f"❌ 未找到 replay_buffer.zarr: {replay_path}")
        return False

    root = zarr.open(str(replay_path), 'r')
    main_episode_ends = root['meta']['episode_ends'][:]
    n_main_episodes = len(main_episode_ends)
    print(f"主数据有 {n_main_episodes} 个episode，episode_ends: {main_episode_ends}")

    # 检查TCP force数据
    tcp_force_path = data_dir / 'tcp_force' / 'tcp_force_data.zarr'
    if not tcp_force_path.exists():
        print(f"❌ 未找到 TCP force数据: {tcp_force_path}")
        return False

    tcp_root = zarr.open(str(tcp_force_path), 'r')
    tcp_force_data = tcp_root['tcp_force'][:]
    tcp_timestamps = tcp_root['timestamp'][:]

    n_tcp_samples = len(tcp_force_data)
    print(f"TCP force数据有 {n_tcp_samples} 个样本")

    # 获取主数据的episode开始和结束时间
    episode_start_times = []
    episode_end_times = []

    for i, end_idx in enumerate(main_episode_ends):
        start_idx = 0 if i == 0 else main_episode_ends[i-1]

        # 获取这个episode的时间戳范围
        episode_timestamps = root['data']['timestamp'][start_idx:end_idx]
        if len(episode_timestamps) > 0:
            episode_start_times.append(float(episode_timestamps[0]))
            episode_end_times.append(float(episode_timestamps[-1]))

    print(f"Episode开始时间: {episode_start_times}")
    print(f"Episode结束时间: {episode_end_times}")

    # 为每个episode找到对应的TCP force数据索引
    tcp_episode_ends = []

    for i, (start_time, end_time) in enumerate(zip(episode_start_times, episode_end_times)):
        # 找到TCP force数据中在这个时间范围内的样本
        mask = (tcp_timestamps >= start_time) & (tcp_timestamps <= end_time)
        tcp_indices = np.where(mask)[0]

        if len(tcp_indices) > 0:
            # 使用最后一个样本的索引作为episode结束
            tcp_episode_ends.append(int(tcp_indices[-1] + 1))  # +1因为episode_ends是结束索引（不包含）
            print(f"Episode {i}: TCP force样本 {tcp_indices[0]} 到 {tcp_indices[-1]} (共 {len(tcp_indices)} 个)")
        else:
            print(f"⚠️ Episode {i}: 没有找到对应的TCP force数据")

    if len(tcp_episode_ends) == 0:
        print("❌ 没有找到任何对应的TCP force数据")
        return False

    print(f"修复后的TCP force episode_ends: {tcp_episode_ends}")

    # 更新TCP force数据的属性
    try:
        # 重新打开为可写模式
        tcp_root_writable = zarr.open(str(tcp_force_path), 'r+')
        tcp_root_writable.attrs['episode_ends'] = tcp_episode_ends
        print("✅ TCP force数据的episode_ends已更新")
        return True
    except Exception as e:
        print(f"❌ 更新TCP force数据失败: {e}")
        return False

def main():
    if len(sys.argv) < 2:
        print("用法: python fix_tcp_force_episode_ends.py <数据目录>")
        print("示例: python fix_tcp_force_episode_ends.py demo_data_test_3")
        sys.exit(1)

    data_dir = sys.argv[1]

    if fix_tcp_force_episode_ends(data_dir):
        print("✅ TCP force数据修复完成")
    else:
        print("❌ TCP force数据修复失败")
        sys.exit(1)

if __name__ == '__main__':
    main()