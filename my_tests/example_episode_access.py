#!/usr/bin/env python3
"""
示例：如何从replay_buffer.zarr中访问不同的Episode数据
"""

import zarr
import numpy as np
from pathlib import Path


def get_episode_slice(replay_buffer, episode_id):
    """
    获取指定Episode的数据切片索引
    
    Args:
        replay_buffer: zarr.Group
        episode_id: int, Episode编号（0-based）
    
    Returns:
        (start_idx, end_idx): Episode的起止索引
    """
    episode_ends = replay_buffer.attrs['episode_ends']
    
    if episode_id >= len(episode_ends):
        raise ValueError(f"Episode {episode_id} 不存在，总共有 {len(episode_ends)} 个Episodes")
    
    start_idx = episode_ends[episode_id - 1] if episode_id > 0 else 0
    end_idx = episode_ends[episode_id]
    
    return start_idx, end_idx


def extract_episode_data(replay_buffer, episode_id):
    """
    提取指定Episode的所有数据
    
    Args:
        replay_buffer: zarr.Group
        episode_id: int, Episode编号（0-based）
    
    Returns:
        dict: Episode的数据
    """
    start_idx, end_idx = get_episode_slice(replay_buffer, episode_id)
    
    # 提取所有数据字段
    episode_data = {}
    for key in replay_buffer['data'].array_keys():
        episode_data[key] = replay_buffer['data'][key][start_idx:end_idx]
    
    return episode_data


def main():
    # 假设replay_buffer路径
    zarr_path = './demo_data/replay_buffer.zarr'
    
    if not Path(zarr_path).exists():
        print(f"❌ 文件不存在: {zarr_path}")
        print("请先运行数据采集程序生成replay_buffer.zarr")
        return
    
    # 加载replay_buffer
    replay_buffer = zarr.open(zarr_path, mode='r')
    
    # 显示基本信息
    episode_ends = replay_buffer.attrs['episode_ends']
    n_episodes = len(episode_ends)
    total_samples = episode_ends[-1] if len(episode_ends) > 0 else 0
    
    print("=" * 70)
    print("📊 Replay Buffer信息")
    print("=" * 70)
    print(f"文件路径: {zarr_path}")
    print(f"总Episodes: {n_episodes}")
    print(f"总样本数: {total_samples}")
    print(f"Episode边界: {episode_ends}")
    
    # 显示可用的数据字段
    print(f"\n📋 可用数据字段:")
    for key in replay_buffer['data'].array_keys():
        shape = replay_buffer['data'][key].shape
        dtype = replay_buffer['data'][key].dtype
        print(f"  {key}: shape={shape}, dtype={dtype}")
    
    # 提取并显示每个Episode的信息
    print(f"\n📁 各Episode详情:")
    for ep_id in range(n_episodes):
        start_idx, end_idx = get_episode_slice(replay_buffer, ep_id)
        n_samples = end_idx - start_idx
        
        # 获取时间信息
        timestamps = replay_buffer['data']['timestamp'][start_idx:end_idx]
        duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0
        
        print(f"  Episode {ep_id}:")
        print(f"    索引范围: [{start_idx}, {end_idx})")
        print(f"    样本数: {n_samples}")
        print(f"    时长: {duration:.2f}秒")
    
    # 示例：提取Episode 0的数据
    if n_episodes > 0:
        print(f"\n🔍 提取Episode 0的数据示例:")
        ep0_data = extract_episode_data(replay_buffer, 0)
        
        print(f"  timestamp: shape={ep0_data['timestamp'].shape}")
        print(f"  robot_eef_pose: shape={ep0_data['robot_eef_pose'].shape}")
        print(f"  robot_tcp_force: shape={ep0_data['robot_tcp_force'].shape}")
        print(f"  action: shape={ep0_data['action'].shape}")
        
        # 显示一些统计信息
        force_data = ep0_data['robot_tcp_force']
        print(f"\n  TCP力统计:")
        print(f"    范围: [{force_data.min():.2f}, {force_data.max():.2f}]")
        print(f"    均值: {force_data.mean():.4f}")
    
    # 示例：对比不同Episode
    if n_episodes > 1:
        print(f"\n📊 对比所有Episodes:")
        for ep_id in range(n_episodes):
            ep_data = extract_episode_data(replay_buffer, ep_id)
            force_data = ep_data['robot_tcp_force']
            print(f"  Episode {ep_id}: 力均值={force_data.mean():.4f}, 力范围=[{force_data.min():.2f}, {force_data.max():.2f}]")
    
    print("\n" + "=" * 70)
    print("✅ 完成！")
    print("=" * 70)
    
    # 代码示例
    print("\n💡 在训练代码中使用Episode数据的示例:")
    print("""
import zarr

# 加载数据
replay_buffer = zarr.open('./demo_data/replay_buffer.zarr', 'r')
episode_ends = replay_buffer.attrs['episode_ends']

# 方法1：手动计算索引
episode_0_start = 0
episode_0_end = episode_ends[0]
episode_0_obs = replay_buffer['data']['robot_eef_pose'][episode_0_start:episode_0_end]

# 方法2：使用循环处理所有Episodes
for ep_id in range(len(episode_ends)):
    start = episode_ends[ep_id-1] if ep_id > 0 else 0
    end = episode_ends[ep_id]
    obs = replay_buffer['data']['robot_eef_pose'][start:end]
    action = replay_buffer['data']['action'][start:end]
    print(f"Episode {ep_id}: obs shape={obs.shape}, action shape={action.shape}")
""")


if __name__ == '__main__':
    main()
