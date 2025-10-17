#!/usr/bin/env python3
"""
示例：如何对齐120Hz TCP力数据和10Hz replay_buffer数据
"""

import json
import numpy as np
import zarr
from pathlib import Path
from scipy.interpolate import interp1d


def load_force_data(json_path):
    """加载120Hz TCP力数据"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def organize_by_episode(force_data):
    """按Episode组织数据"""
    episodes = {}
    for sample in force_data:
        ep_id = sample.get('episode_id', -1)
        if ep_id >= 0:  # 只处理录制的数据
            if ep_id not in episodes:
                episodes[ep_id] = []
            episodes[ep_id].append(sample)
    return episodes


def align_episode_data(replay_buffer, force_episodes, episode_id):
    """
    对齐单个Episode的10Hz和120Hz数据
    
    Args:
        replay_buffer: zarr.Group
        force_episodes: dict, {episode_id: [samples]}
        episode_id: int
    
    Returns:
        dict with aligned data
    """
    # 获取Episode边界
    episode_ends = replay_buffer.attrs['episode_ends']
    start_idx = episode_ends[episode_id - 1] if episode_id > 0 else 0
    end_idx = episode_ends[episode_id]
    
    # 获取10Hz数据
    data_10hz = {
        'timestamp': replay_buffer['data']['timestamp'][start_idx:end_idx],
        'robot_eef_pose': replay_buffer['data']['robot_eef_pose'][start_idx:end_idx],
        'robot_tcp_force': replay_buffer['data']['robot_tcp_force'][start_idx:end_idx],
        'action': replay_buffer['data']['action'][start_idx:end_idx],
    }
    
    # 获取120Hz数据
    if episode_id not in force_episodes:
        print(f"⚠️  Warning: Episode {episode_id} not found in 120Hz data")
        return None
    
    force_samples = force_episodes[episode_id]
    timestamps_120hz = np.array([s['timestamp'] for s in force_samples])
    forces_120hz = np.array([s['tcp_force'] for s in force_samples])
    
    # 方法1：在10Hz时间戳上采样120Hz数据（下采样）
    force_interp = interp1d(
        timestamps_120hz,
        forces_120hz,
        axis=0,
        kind='linear',
        bounds_error=False,
        fill_value='extrapolate'
    )
    forces_aligned = force_interp(data_10hz['timestamp'])
    
    return {
        'timestamp': data_10hz['timestamp'],
        'robot_eef_pose': data_10hz['robot_eef_pose'],
        'robot_tcp_force_10hz': data_10hz['robot_tcp_force'],  # 10Hz采样
        'robot_tcp_force_120hz': forces_aligned,  # 120Hz采样（对齐到10Hz时间戳）
        'robot_tcp_force_120hz_raw': forces_120hz,  # 原始120Hz数据
        'timestamps_120hz_raw': timestamps_120hz,  # 原始120Hz时间戳
        'action': data_10hz['action'],
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='对齐120Hz和10Hz数据示例')
    parser.add_argument('--zarr', required=True, help='replay_buffer.zarr路径')
    parser.add_argument('--force-json', required=True, help='tcp_force_data.json路径')
    parser.add_argument('--episode', type=int, default=0, help='要对齐的Episode ID')
    parser.add_argument('--output', '-o', help='输出文件路径（可选）')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("📊 数据对齐示例")
    print("=" * 70)
    
    # 加载数据
    print(f"\n1️⃣  加载数据...")
    replay_buffer = zarr.open(args.zarr, mode='r')
    force_data = load_force_data(args.force_json)
    force_episodes = organize_by_episode(force_data)
    
    print(f"   replay_buffer: {len(replay_buffer.attrs['episode_ends'])} Episodes")
    print(f"   force_data: {len(force_episodes)} Episodes, {len(force_data)} 总样本")
    
    # 对齐数据
    print(f"\n2️⃣  对齐Episode {args.episode}...")
    aligned = align_episode_data(replay_buffer, force_episodes, args.episode)
    
    if aligned is None:
        print("❌ 对齐失败")
        return
    
    # 显示结果
    print(f"\n✅ 对齐成功！")
    print(f"   时间范围: {aligned['timestamp'][0]:.2f} ~ {aligned['timestamp'][-1]:.2f}")
    print(f"   时长: {aligned['timestamp'][-1] - aligned['timestamp'][0]:.2f} 秒")
    print(f"   10Hz样本数: {len(aligned['timestamp'])}")
    print(f"   120Hz原始样本数: {len(aligned['timestamps_120hz_raw'])}")
    
    # 对比10Hz和120Hz的力数据
    print(f"\n📊 力数据对比:")
    force_10hz = aligned['robot_tcp_force_10hz']
    force_120hz = aligned['robot_tcp_force_120hz']
    
    print(f"   10Hz力 - 范围: [{force_10hz[:, :3].min():.2f}, {force_10hz[:, :3].max():.2f}] N")
    print(f"   10Hz力 - 均值: {force_10hz[:, :3].mean(axis=0)}")
    print(f"   120Hz力(对齐) - 范围: [{force_120hz[:, :3].min():.2f}, {force_120hz[:, :3].max():.2f}] N")
    print(f"   120Hz力(对齐) - 均值: {force_120hz[:, :3].mean(axis=0)}")
    
    # 计算差异
    diff = np.abs(force_10hz - force_120hz)
    print(f"   差异 - 最大: {diff.max():.4f}")
    print(f"   差异 - 均值: {diff.mean():.4f}")
    
    # 保存结果（可选）
    if args.output:
        output_path = Path(args.output)
        np.savez(
            output_path,
            timestamp=aligned['timestamp'],
            robot_eef_pose=aligned['robot_eef_pose'],
            robot_tcp_force_10hz=aligned['robot_tcp_force_10hz'],
            robot_tcp_force_120hz=aligned['robot_tcp_force_120hz'],
            robot_tcp_force_120hz_raw=aligned['robot_tcp_force_120hz_raw'],
            timestamps_120hz_raw=aligned['timestamps_120hz_raw'],
            action=aligned['action']
        )
        print(f"\n💾 对齐数据已保存到: {output_path}")
    
    print("\n" + "=" * 70)
    print("✅ 完成！")
    print("=" * 70)
    
    # 可视化（可选）
    try:
        import matplotlib.pyplot as plt
        
        print("\n📈 生成可视化...")
        fig, axes = plt.subplots(3, 1, figsize=(15, 10))
        
        time_rel = aligned['timestamp'] - aligned['timestamp'][0]
        time_120hz_rel = aligned['timestamps_120hz_raw'] - aligned['timestamp'][0]
        
        # 力 (Fx, Fy, Fz)
        axes[0].plot(time_rel, force_10hz[:, 0], 'o-', label='10Hz Fx', markersize=3, alpha=0.7)
        axes[0].plot(time_120hz_rel, aligned['robot_tcp_force_120hz_raw'][:, 0], 
                    '-', label='120Hz Fx', linewidth=0.5, alpha=0.5)
        axes[0].set_ylabel('Fx (N)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_title(f'Episode {args.episode} - TCP Force Comparison (10Hz vs 120Hz)')
        
        axes[1].plot(time_rel, force_10hz[:, 1], 'o-', label='10Hz Fy', markersize=3, alpha=0.7)
        axes[1].plot(time_120hz_rel, aligned['robot_tcp_force_120hz_raw'][:, 1], 
                    '-', label='120Hz Fy', linewidth=0.5, alpha=0.5)
        axes[1].set_ylabel('Fy (N)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(time_rel, force_10hz[:, 2], 'o-', label='10Hz Fz', markersize=3, alpha=0.7)
        axes[2].plot(time_120hz_rel, aligned['robot_tcp_force_120hz_raw'][:, 2], 
                    '-', label='120Hz Fz', linewidth=0.5, alpha=0.5)
        axes[2].set_xlabel('Time (s)')
        axes[2].set_ylabel('Fz (N)')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_image = Path(args.output).with_suffix('.png') if args.output else 'alignment_comparison.png'
        plt.savefig(output_image, dpi=150, bbox_inches='tight')
        print(f"   可视化已保存到: {output_image}")
        
    except ImportError:
        print("⚠️  matplotlib未安装，跳过可视化")


if __name__ == '__main__':
    main()
