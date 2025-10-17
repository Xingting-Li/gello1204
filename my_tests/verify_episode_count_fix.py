#!/usr/bin/env python3
"""
验证修复后60Hz TCP力记录的episode数量是否与10Hz一致
"""
import zarr
from diffusion_policy.common.replay_buffer import ReplayBuffer

# 检查高频TCP力数据
print("=== 高频TCP力数据 (60Hz) ===")
tcp_force_zarr = zarr.open('demo_data_train/tcp_force_data.zarr', mode='r')
tcp_force_episode_ends = list(tcp_force_zarr.attrs['episode_ends'])
n_tcp_force_episodes = len(tcp_force_episode_ends)
total_samples = len(tcp_force_zarr['tcp_force'])

print(f"总样本数: {total_samples}")
print(f"总episodes: {n_tcp_force_episodes}")
print(f"episode_ends: {tcp_force_episode_ends}")
print()

for i, end_idx in enumerate(tcp_force_episode_ends):
    start_idx = tcp_force_episode_ends[i-1] if i > 0 else 0
    n_samples = end_idx - start_idx
    duration = n_samples / 60.0  # 假设60Hz
    frequency = n_samples / (tcp_force_zarr['timestamp'][end_idx-1] - tcp_force_zarr['timestamp'][start_idx])
    print(f"  Episode {i}: {n_samples} 样本 ({duration:.2f}秒 @ {frequency:.1f}Hz)")

# 检查replay buffer
print("\n=== Replay Buffer (10Hz) ===")
replay = ReplayBuffer.create_from_path('demo_data_train/replay_buffer.zarr', mode='r')
print(f"总episodes: {replay.n_episodes}")
print()

for i in range(replay.n_episodes):
    episode = replay.get_episode(i)
    n_samples = len(episode['timestamp'])
    duration = n_samples / 10.0
    print(f"  Episode {i}: {n_samples} 样本 ({duration:.1f}秒)")

# 验证
print("\n=== 验证 ===")
if n_tcp_force_episodes == replay.n_episodes:
    print(f"✅ Episode数量一致: {n_tcp_force_episodes} episodes")
else:
    print(f"❌ Episode数量不一致:")
    print(f"   60Hz TCP力: {n_tcp_force_episodes} episodes")
    print(f"   10Hz Replay: {replay.n_episodes} episodes")
