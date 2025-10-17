#!/usr/bin/env python3
"""
检查10Hz和60Hz TCP力数据的时间戳对齐问题
"""
import zarr
import numpy as np
from diffusion_policy.common.replay_buffer import ReplayBuffer

# 检查replay buffer (10Hz)
print("=== Replay Buffer (10Hz) ===")
replay = ReplayBuffer.create_from_path('demo_data_train/replay_buffer.zarr', mode='r')

for ep_idx in range(replay.n_episodes):
    episode = replay.get_episode(ep_idx)
    timestamps = episode['timestamp']
    tcp_force = episode['robot_tcp_force']
    
    # 转换为相对时间（从episode开始）
    start_time = timestamps[0]
    relative_times = timestamps - start_time
    
    print(f"\nEpisode {ep_idx}:")
    print(f"  总样本数: {len(timestamps)}")
    print(f"  绝对时间范围: {timestamps[0]:.3f} - {timestamps[-1]:.3f}")
    print(f"  相对时间范围: {relative_times[0]:.3f}s - {relative_times[-1]:.3f}s")
    print(f"  持续时间: {relative_times[-1]:.2f}s")
    print(f"  TCP力范围: [{tcp_force.min():.2f}, {tcp_force.max():.2f}]")
    
    # 找到力变化显著的时刻（可能是接触或施力）
    force_magnitude = np.linalg.norm(tcp_force[:, :3], axis=1)  # 只看Fx,Fy,Fz
    significant_force_idx = np.where(force_magnitude > 5.0)[0]
    if len(significant_force_idx) > 0:
        print(f"  显著力(>5N)出现时刻: {relative_times[significant_force_idx[0]]:.2f}s - {relative_times[significant_force_idx[-1]]:.2f}s")

# 检查高频TCP力 (60Hz)
print("\n\n=== TCP Force Data (60Hz) ===")
tcp_force_zarr = zarr.open('demo_data_train/tcp_force/tcp_force_data.zarr', mode='r')
tcp_force_timestamps = tcp_force_zarr['timestamp'][:]
tcp_force_data = tcp_force_zarr['tcp_force'][:]
episode_ends = list(tcp_force_zarr.attrs['episode_ends'])

start_idx = 0
for ep_idx, end_idx in enumerate(episode_ends):
    ep_timestamps = tcp_force_timestamps[start_idx:end_idx]
    ep_force = tcp_force_data[start_idx:end_idx]
    
    # 转换为相对时间
    ep_start_time = ep_timestamps[0]
    relative_times = ep_timestamps - ep_start_time
    
    print(f"\nEpisode {ep_idx}:")
    print(f"  总样本数: {len(ep_timestamps)}")
    print(f"  绝对时间范围: {ep_timestamps[0]:.3f} - {ep_timestamps[-1]:.3f}")
    print(f"  相对时间范围: {relative_times[0]:.3f}s - {relative_times[-1]:.3f}s")
    print(f"  持续时间: {relative_times[-1]:.2f}s")
    print(f"  TCP力范围: [{ep_force.min():.2f}, {ep_force.max():.2f}]")
    
    # 找到力变化显著的时刻
    force_magnitude = np.linalg.norm(ep_force[:, :3], axis=1)
    significant_force_idx = np.where(force_magnitude > 5.0)[0]
    if len(significant_force_idx) > 0:
        print(f"  显著力(>5N)出现时刻: {relative_times[significant_force_idx[0]]:.2f}s - {relative_times[significant_force_idx[-1]]:.2f}s")
    
    start_idx = end_idx

# 对比绝对时间戳差异
print("\n\n=== 时间戳对齐检查 ===")
replay = ReplayBuffer.create_from_path('demo_data_train/replay_buffer.zarr', mode='r')

for ep_idx in range(min(replay.n_episodes, len(episode_ends))):
    ep_10hz = replay.get_episode(ep_idx)
    ts_10hz = ep_10hz['timestamp']
    
    # 60Hz数据
    if ep_idx == 0:
        ep_start_idx = 0
    else:
        ep_start_idx = episode_ends[ep_idx - 1]
    ep_end_idx = episode_ends[ep_idx]
    ts_60hz = tcp_force_timestamps[ep_start_idx:ep_end_idx]
    
    print(f"\nEpisode {ep_idx}:")
    print(f"  10Hz 开始时间: {ts_10hz[0]:.3f}")
    print(f"  60Hz 开始时间: {ts_60hz[0]:.3f}")
    print(f"  时间差: {ts_60hz[0] - ts_10hz[0]:.3f}s")
    print(f"  10Hz 结束时间: {ts_10hz[-1]:.3f}")
    print(f"  60Hz 结束时间: {ts_60hz[-1]:.3f}")
    print(f"  结束时间差: {ts_60hz[-1] - ts_10hz[-1]:.3f}s")
