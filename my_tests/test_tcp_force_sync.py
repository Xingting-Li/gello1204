#!/usr/bin/env python3
"""
测试TCP force数据和主数据的同步性
检查它们是否在同一时间结束
"""

import zarr
import numpy as np
from pathlib import Path

def check_sync(data_dir):
    data_dir = Path(data_dir)
    
    # 读取主数据
    replay_buffer = zarr.open(str(data_dir / 'replay_buffer.zarr'), 'r')
    episode_ends = replay_buffer['meta']['episode_ends'][:]
    main_timestamps = replay_buffer['data']['timestamp'][:]
    
    # 读取TCP force数据
    tcp_force_store = zarr.open(str(data_dir / 'tcp_force_data.zarr'), 'r')
    tcp_force_group = tcp_force_store['tcp_force']
    tcp_timestamp_group = tcp_force_store['timestamp']
    
    print(f"数据目录: {data_dir}")
    print(f"Episode数量: {len(episode_ends)}")
    print("=" * 80)
    
    for episode_idx in range(len(episode_ends)):
        # 主数据的时间范围
        main_start = 0 if episode_idx == 0 else episode_ends[episode_idx - 1]
        main_end = episode_ends[episode_idx]
        main_episode_timestamps = main_timestamps[main_start:main_end]
        main_first = main_episode_timestamps[0]
        main_last = main_episode_timestamps[-1]
        main_duration = main_last - main_first
        main_count = len(main_episode_timestamps)
        
        # TCP force数据
        episode_key = str(episode_idx)
        if episode_key not in tcp_force_group:
            # 尝试浮点格式
            episode_key = f"{float(episode_idx):.1f}"
        
        if episode_key in tcp_force_group:
            tcp_timestamps = tcp_timestamp_group[episode_key][:]
            tcp_first = tcp_timestamps[0]
            tcp_last = tcp_timestamps[-1]
            tcp_duration = tcp_last - tcp_first
            tcp_count = len(tcp_timestamps)
            
            # 计算时间差异
            start_diff = tcp_first - main_first
            end_diff = tcp_last - main_last
            
            print(f"\nEpisode {episode_idx}:")
            print(f"  主数据 (10Hz): {main_count}帧, 时长 {main_duration:.3f}s")
            print(f"    首帧时间: {main_first:.3f}")
            print(f"    末帧时间: {main_last:.3f}")
            print(f"  TCP力 (60Hz): {tcp_count}帧, 时长 {tcp_duration:.3f}s")
            print(f"    首帧时间: {tcp_first:.3f}")
            print(f"    末帧时间: {tcp_last:.3f}")
            print(f"  时间差异:")
            print(f"    开始时间差: {start_diff*1000:.1f}ms {'✓' if abs(start_diff) < 0.2 else '✗'}")
            print(f"    结束时间差: {end_diff*1000:.1f}ms {'✓' if abs(end_diff) < 0.2 else '✗'}")
            print(f"  帧数比例: {tcp_count/main_count:.2f} (理想值: 6.0)")
            
            # 判断是否同步良好
            if abs(end_diff) < 0.2:  # 200ms容差
                print(f"  状态: ✓ 同步良好")
            else:
                print(f"  状态: ✗ 不同步 (末帧相差{abs(end_diff)*1000:.0f}ms)")
        else:
            print(f"\nEpisode {episode_idx}: ⚠️  TCP force数据缺失")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        check_sync(sys.argv[1])
    else:
        print("用法: python test_tcp_force_sync.py <data_directory>")
        print("示例: python test_tcp_force_sync.py demo_data_test_23")
