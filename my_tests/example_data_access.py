#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
示例：如何访问replay_buffer.zarr和tcp_force_data.json中的Episode数据
"""

import json
import zarr
import numpy as np

def demo_zarr_access(zarr_path):
    """演示如何访问zarr中的Episode数据"""
    print("=" * 70)
    print("📦 replay_buffer.zarr (10Hz) - Episode访问方式")
    print("=" * 70)
    
    # 打开zarr文件
    rb = zarr.open(zarr_path, 'r')
    
    # 获取Episode边界
    episode_ends = rb.attrs['episode_ends']
    n_episodes = len(episode_ends)
    
    print(f"\n总Episode数: {n_episodes}")
    print(f"Episode边界: {episode_ends}")
    
    # 获取所有数据（连续存储）
    all_tcp_force = rb['data']['robot_tcp_force'][:]
    all_timestamps = rb['data']['timestamp'][:]
    
    print(f"\n所有数据shape: {all_tcp_force.shape}")
    print(f"  ↑ 包含所有{n_episodes}个Episode的数据，连续存储")
    
    # 访问各个Episode
    print(f"\n各Episode数据：")
    for i in range(n_episodes):
        start_idx = episode_ends[i-1] if i > 0 else 0
        end_idx = episode_ends[i]
        
        ep_force = all_tcp_force[start_idx:end_idx]
        ep_time = all_timestamps[start_idx:end_idx]
        duration = ep_time[-1] - ep_time[0] if len(ep_time) > 1 else 0
        
        print(f"  Episode {i}:")
        print(f"    索引范围: [{start_idx}:{end_idx}]")
        print(f"    样本数: {len(ep_force)}")
        print(f"    时长: {duration:.2f}秒")
        print(f"    平均力: {ep_force[:, :3].mean(axis=0)}")
    
    print("\n💡 关键点：")
    print("  - 所有Episode的数据连续存储在同一个数组中")
    print("  - 通过episode_ends来标记每个Episode的边界")
    print("  - 使用切片访问特定Episode：data[start:end]")


def demo_json_access(json_path):
    """演示如何访问JSON中的Episode数据"""
    print("\n" + "=" * 70)
    print("📄 tcp_force_data.json (120Hz) - Episode访问方式")
    print("=" * 70)
    
    # 加载JSON数据
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # 提取episode_id
    episode_ids = [s['episode_id'] for s in data]
    unique_episodes = sorted(set(ep_id for ep_id in episode_ids if ep_id >= 0))
    
    print(f"\n总样本数: {len(data)}")
    print(f"总Episode数: {len(unique_episodes)}")
    print(f"Episode列表: {unique_episodes}")
    
    # 按Episode组织数据
    print(f"\n各Episode数据：")
    for ep_id in unique_episodes:
        ep_samples = [s for s in data if s['episode_id'] == ep_id]
        timestamps = np.array([s['timestamp'] for s in ep_samples])
        forces = np.array([s['tcp_force'] for s in ep_samples])
        duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0
        
        print(f"  Episode {ep_id}:")
        print(f"    样本数: {len(ep_samples)}")
        print(f"    时长: {duration:.2f}秒")
        print(f"    平均力: {forces[:, :3].mean(axis=0)}")
    
    print("\n💡 关键点：")
    print("  - 所有Episode的数据连续存储在同一个列表中")
    print("  - 每个样本包含episode_id字段标记所属Episode")
    print("  - 使用列表推导式过滤特定Episode：[s for s in data if s['episode_id'] == N]")


def demo_data_correspondence():
    """演示两种数据格式的对应关系"""
    print("\n" + "=" * 70)
    print("🔗 数据格式对应关系")
    print("=" * 70)
    
    print("\n相同点：")
    print("  ✅ 都是连续存储所有Episode的数据")
    print("  ✅ 都可以按Episode分组访问")
    print("  ✅ 都支持累积追加新Episode")
    print("  ✅ Episode编号完全对应（0, 1, 2, ...）")
    
    print("\n不同点：")
    print("  📊 replay_buffer.zarr:")
    print("    - 使用episode_ends数组标记边界")
    print("    - 通过索引切片访问Episode")
    print("    - 示例: data[100:250] 获取Episode 1")
    
    print("\n  📄 tcp_force_data.json:")
    print("    - 每个样本包含episode_id字段")
    print("    - 通过过滤episode_id访问Episode")
    print("    - 示例: [s for s in data if s['episode_id'] == 1]")
    
    print("\n📈 采样率对应关系：")
    print("  - replay_buffer: 10Hz → Episode 0约100个样本")
    print("  - tcp_force_data: 120Hz → Episode 0约1200个样本 (100×12)")
    print("  - 时间戳可以直接对齐")


def demo_alignment_example(zarr_path, json_path):
    """演示如何对齐两种数据"""
    print("\n" + "=" * 70)
    print("🎯 数据对齐示例 - Episode 0")
    print("=" * 70)
    
    try:
        # 加载zarr数据
        rb = zarr.open(zarr_path, 'r')
        episode_ends = rb.attrs['episode_ends']
        
        # Episode 0的10Hz数据
        ep0_end = episode_ends[0]
        timestamps_10hz = rb['data']['timestamp'][0:ep0_end]
        force_10hz = rb['data']['robot_tcp_force'][0:ep0_end]
        
        # 加载JSON数据
        with open(json_path, 'r') as f:
            force_data = json.load(f)
        
        # Episode 0的120Hz数据
        ep0_120hz = [s for s in force_data if s['episode_id'] == 0]
        timestamps_120hz = np.array([s['timestamp'] for s in ep0_120hz])
        force_120hz = np.array([s['tcp_force'] for s in ep0_120hz])
        
        print(f"\nEpisode 0数据：")
        print(f"  10Hz: {len(timestamps_10hz)} 样本")
        print(f"  120Hz: {len(timestamps_120hz)} 样本")
        print(f"  采样率比: {len(timestamps_120hz) / len(timestamps_10hz):.1f}:1")
        
        print(f"\n时间范围：")
        print(f"  10Hz: {timestamps_10hz[0]:.2f} ~ {timestamps_10hz[-1]:.2f}")
        print(f"  120Hz: {timestamps_120hz[0]:.2f} ~ {timestamps_120hz[-1]:.2f}")
        
        # 对齐演示
        from scipy.interpolate import interp1d
        
        force_interp = interp1d(timestamps_120hz, force_120hz, axis=0, kind='linear')
        force_120hz_aligned = force_interp(timestamps_10hz)
        
        print(f"\n对齐后：")
        print(f"  force_10hz shape: {force_10hz.shape}")
        print(f"  force_120hz_aligned shape: {force_120hz_aligned.shape}")
        print(f"  ✅ Shape匹配！可以一起用于训练")
        
    except Exception as e:
        print(f"\n⚠️  示例需要实际数据文件: {e}")
        print("   请先采集数据后再运行此示例")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Episode数据访问示例')
    parser.add_argument('--zarr', help='replay_buffer.zarr路径')
    parser.add_argument('--json', help='tcp_force_data.json路径')
    
    args = parser.parse_args()
    
    # 显示概念演示
    demo_data_correspondence()
    
    # 如果提供了实际文件，展示真实数据
    if args.zarr and args.json:
        try:
            demo_zarr_access(args.zarr)
            demo_json_access(args.json)
            demo_alignment_example(args.zarr, args.json)
        except Exception as e:
            print(f"\n❌ 读取文件失败: {e}")
    else:
        print("\n" + "=" * 70)
        print("💡 提示：")
        print("=" * 70)
        print("要查看实际数据示例，请运行：")
        print("  python example_data_access.py \\")
        print("    --zarr ./demo_data/replay_buffer.zarr \\")
        print("    --json ./tcp_force_logs/tcp_force_data.json")
        print("\n先采集数据：")
        print("  python my_real_robot_force.py -o ./demo_data -ri 192.168.3.4 --tcp_force_log_dir ./tcp_force_logs")
    
    print("\n" + "=" * 70)
    print("✅ 总结")
    print("=" * 70)
    print("1. replay_buffer.zarr **包含所有Episode**，连续存储")
    print("2. tcp_force_data.json **包含所有Episode**，连续存储")
    print("3. 两者采用相同的组织逻辑，只是标记方式不同")
    print("4. Episode编号完全对应，方便对齐")
    print("=" * 70)


if __name__ == '__main__':
    main()
