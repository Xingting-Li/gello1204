#!/usr/bin/env python3
"""
检查高频TCP力数据记录的正确性
"""
import zarr
import numpy as np
import sys
from pathlib import Path

def check_tcp_force_data(data_dir):
    """检查TCP力数据的完整性和正确性"""
    
    # 检查高频TCP力数据
    tcp_force_zarr_path = Path(data_dir) / 'tcp_force_data.zarr'
    if not tcp_force_zarr_path.exists():
        print(f"❌ 高频TCP力数据文件不存在: {tcp_force_zarr_path}")
        return
    
    print(f"✓ 找到高频TCP力数据文件: {tcp_force_zarr_path}")
    
    # 打开zarr文件
    tcp_force_store = zarr.open(str(tcp_force_zarr_path), mode='r')
    
    # 检查数据集
    print(f"\n📊 数据集信息:")
    print(f"  - tcp_force shape: {tcp_force_store['tcp_force'].shape}")
    print(f"  - timestamp shape: {tcp_force_store['timestamp'].shape}")
    
    # 检查episode_ends
    if 'episode_ends' in tcp_force_store.attrs:
        episode_ends = tcp_force_store.attrs['episode_ends']
        print(f"\n📁 Episode 信息:")
        print(f"  - 总episodes数: {len(episode_ends)}")
        print(f"  - episode_ends: {episode_ends}")
        
        # 计算每个episode的样本数
        print(f"\n📈 每个Episode的样本数:")
        episode_starts = [0] + list(episode_ends[:-1])
        for i, (start, end) in enumerate(zip(episode_starts, episode_ends)):
            n_samples = end - start
            print(f"  - Episode {i}: {n_samples} 样本 (索引 {start} 到 {end})")
            
            # 检查时间戳的连续性
            if n_samples > 0:
                timestamps = tcp_force_store['timestamp'][start:end]
                if len(timestamps) > 1:
                    time_diffs = np.diff(timestamps)
                    avg_dt = np.mean(time_diffs)
                    std_dt = np.std(time_diffs)
                    estimated_freq = 1.0 / avg_dt if avg_dt > 0 else 0
                    print(f"    平均采样间隔: {avg_dt*1000:.2f} ms (估计频率: {estimated_freq:.1f} Hz)")
                    print(f"    采样间隔标准差: {std_dt*1000:.2f} ms")
                    print(f"    总时长: {timestamps[-1] - timestamps[0]:.2f} 秒")
    else:
        print(f"\n⚠ 警告: 没有找到episode_ends属性")
    
    # 检查数据值的合理性
    tcp_forces = tcp_force_store['tcp_force'][:]
    print(f"\n📊 TCP力数据统计:")
    for i in range(6):
        axis_name = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'][i]
        print(f"  - {axis_name}: min={tcp_forces[:, i].min():.2f}, "
              f"max={tcp_forces[:, i].max():.2f}, "
              f"mean={tcp_forces[:, i].mean():.2f}, "
              f"std={tcp_forces[:, i].std():.2f}")
    
    # 检查replay_buffer中的10Hz TCP力数据作为对比
    replay_buffer_path = Path(data_dir).parent / 'replay_buffer.zarr'
    if replay_buffer_path.exists():
        print(f"\n\n📦 对比: Replay Buffer 中的 10Hz TCP力数据")
        replay_buffer = zarr.open(str(replay_buffer_path), mode='r')
        
        if 'data' in replay_buffer and 'robot_tcp_force' in replay_buffer['data']:
            tcp_force_10hz = replay_buffer['data']['robot_tcp_force']
            print(f"  - shape: {tcp_force_10hz.shape}")
            
            if 'meta' in replay_buffer and 'episode_ends' in replay_buffer['meta'].attrs:
                episode_ends_10hz = replay_buffer['meta'].attrs['episode_ends']
                print(f"  - episodes数: {len(episode_ends_10hz)}")
                print(f"  - episode_ends: {episode_ends_10hz}")
                
                print(f"\n  每个Episode的样本数 (10Hz):")
                episode_starts = [0] + list(episode_ends_10hz[:-1])
                for i, (start, end) in enumerate(zip(episode_starts, episode_ends_10hz)):
                    n_samples = end - start
                    print(f"    - Episode {i}: {n_samples} 样本")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python check_tcp_force_data.py <data_directory>")
        print("Example: python check_tcp_force_data.py demo_data_train/tcp_force")
        sys.exit(1)
    
    data_dir = sys.argv[1]
    check_tcp_force_data(data_dir)
