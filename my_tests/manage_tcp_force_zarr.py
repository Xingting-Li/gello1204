#!/usr/bin/env python3
"""
TCP力数据管理工具 - Zarr格式（使用episode_ends）

Usage:
    python manage_tcp_force_zarr.py info tcp_force_data.zarr
    python manage_tcp_force_zarr.py extract tcp_force_data.zarr --episode 0
    python manage_tcp_force_zarr.py visualize tcp_force_data.zarr --episode 0
    python manage_tcp_force_zarr.py compare tcp_force_data.zarr replay_buffer.zarr
"""

import argparse
import zarr
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def show_info(zarr_path):
    """显示TCP力数据信息"""
    store = zarr.open(str(zarr_path), mode='r')
    
    if 'tcp_force' not in store:
        print(f"❌ {zarr_path} 不是有效的TCP力数据文件")
        return
    
    tcp_force = store['tcp_force']
    timestamp = store['timestamp']
    episode_ends = store.attrs.get('episode_ends', [])
    
    print("=" * 60)
    print(f"📊 TCP力数据信息: {zarr_path}")
    print("=" * 60)
    print(f"总样本数: {len(tcp_force)}")
    print(f"Episode数: {len(episode_ends)}")
    print(f"数据shape: {tcp_force.shape}")
    print(f"时间范围: {timestamp[0]:.2f} - {timestamp[-1]:.2f}秒")
    print(f"采样频率: {len(tcp_force) / (timestamp[-1] - timestamp[0]) if len(tcp_force) > 1 else 0:.1f} Hz")
    print()
    
    print("📋 Episode详情:")
    print("-" * 60)
    print(f"{'Episode':<10} {'起始索引':<12} {'结束索引':<12} {'样本数':<10}")
    print("-" * 60)
    
    for i, end_idx in enumerate(episode_ends):
        start_idx = 0 if i == 0 else episode_ends[i-1]
        n_samples = end_idx - start_idx
        print(f"{i:<10} {start_idx:<12} {end_idx:<12} {n_samples:<10}")
    print("=" * 60)


def extract_episode(zarr_path, episode_id, output_path=None):
    """提取指定Episode的数据"""
    store = zarr.open(str(zarr_path), mode='r')
    
    if 'tcp_force' not in store:
        print(f"❌ {zarr_path} 不是有效的TCP力数据文件")
        return
    
    episode_ends = store.attrs.get('episode_ends', [])
    
    if episode_id >= len(episode_ends):
        print(f"❌ Episode {episode_id} 不存在（共有 {len(episode_ends)} episodes）")
        return
    
    # 计算索引
    start_idx = 0 if episode_id == 0 else episode_ends[episode_id - 1]
    end_idx = episode_ends[episode_id]
    
    # 提取数据
    tcp_force = store['tcp_force'][start_idx:end_idx]
    timestamp = store['timestamp'][start_idx:end_idx]
    
    print(f"✅ Episode {episode_id}: [{start_idx}:{end_idx}] = {len(tcp_force)} samples")
    print(f"   力范围:")
    print(f"     Fx: [{tcp_force[:, 0].min():.2f}, {tcp_force[:, 0].max():.2f}] N")
    print(f"     Fy: [{tcp_force[:, 1].min():.2f}, {tcp_force[:, 1].max():.2f}] N")
    print(f"     Fz: [{tcp_force[:, 2].min():.2f}, {tcp_force[:, 2].max():.2f}] N")
    print(f"   力矩范围:")
    print(f"     Mx: [{tcp_force[:, 3].min():.2f}, {tcp_force[:, 3].max():.2f}] Nm")
    print(f"     My: [{tcp_force[:, 4].min():.2f}, {tcp_force[:, 4].max():.2f}] Nm")
    print(f"     Mz: [{tcp_force[:, 5].min():.2f}, {tcp_force[:, 5].max():.2f}] Nm")
    
    if output_path:
        np.savez(output_path, tcp_force=tcp_force, timestamp=timestamp)
        print(f"💾 已保存到: {output_path}")
    
    return tcp_force, timestamp


def visualize_episode(zarr_path, episode_id):
    """可视化指定Episode的力数据"""
    tcp_force, timestamp = extract_episode(zarr_path, episode_id)
    
    if tcp_force is None:
        return
    
    # 归一化时间
    time_rel = timestamp - timestamp[0]
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # 力
    axes[0].plot(time_rel, tcp_force[:, 0], label='Fx', linewidth=0.8)
    axes[0].plot(time_rel, tcp_force[:, 1], label='Fy', linewidth=0.8)
    axes[0].plot(time_rel, tcp_force[:, 2], label='Fz', linewidth=0.8)
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Force (N)')
    axes[0].set_title(f'Episode {episode_id} - TCP Force')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 力矩
    axes[1].plot(time_rel, tcp_force[:, 3], label='Mx', linewidth=0.8)
    axes[1].plot(time_rel, tcp_force[:, 4], label='My', linewidth=0.8)
    axes[1].plot(time_rel, tcp_force[:, 5], label='Mz', linewidth=0.8)
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Torque (Nm)')
    axes[1].set_title(f'Episode {episode_id} - TCP Torque')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def compare_with_replay_buffer(force_zarr_path, replay_zarr_path):
    """对比TCP力数据和replay_buffer的Episode组织"""
    force_store = zarr.open(str(force_zarr_path), mode='r')
    replay_store = zarr.open(str(replay_zarr_path), mode='r')
    
    force_episode_ends = force_store.attrs.get('episode_ends', [])
    replay_episode_ends = replay_store.attrs.get('episode_ends', [])
    
    print("=" * 80)
    print("📊 数据对比")
    print("=" * 80)
    
    print(f"\n120Hz TCP力数据 ({force_zarr_path}):")
    print(f"  Total samples: {len(force_store['tcp_force'])}")
    print(f"  Episodes: {len(force_episode_ends)}")
    print(f"  Episode ends: {force_episode_ends[:5]}{'...' if len(force_episode_ends) > 5 else ''}")
    
    print(f"\n10Hz replay_buffer ({replay_zarr_path}):")
    print(f"  Total samples: {len(replay_store['action'])}")
    print(f"  Episodes: {len(replay_episode_ends)}")
    print(f"  Episode ends: {replay_episode_ends[:5]}{'...' if len(replay_episode_ends) > 5 else ''}")
    
    print("\n" + "=" * 80)
    print("Episode对比:")
    print("-" * 80)
    print(f"{'Episode':<10} {'120Hz样本数':<15} {'10Hz样本数':<15} {'比率':<10}")
    print("-" * 80)
    
    n_episodes = min(len(force_episode_ends), len(replay_episode_ends))
    for i in range(n_episodes):
        force_start = 0 if i == 0 else force_episode_ends[i-1]
        force_end = force_episode_ends[i]
        force_n = force_end - force_start
        
        replay_start = 0 if i == 0 else replay_episode_ends[i-1]
        replay_end = replay_episode_ends[i]
        replay_n = replay_end - replay_start
        
        ratio = force_n / replay_n if replay_n > 0 else 0
        print(f"{i:<10} {force_n:<15} {replay_n:<15} {ratio:<10.1f}x")
    
    print("=" * 80)


def clear_data(zarr_path):
    """清空所有数据"""
    import shutil
    if Path(zarr_path).exists():
        confirm = input(f"⚠️  确定要删除 {zarr_path} 吗？(yes/no): ")
        if confirm.lower() == 'yes':
            shutil.rmtree(zarr_path)
            print(f"✅ 已删除: {zarr_path}")
        else:
            print("❌ 取消操作")
    else:
        print(f"❌ 文件不存在: {zarr_path}")


def main():
    parser = argparse.ArgumentParser(description='TCP力数据管理工具（Zarr格式）')
    subparsers = parser.add_subparsers(dest='command', help='子命令')
    
    # info命令
    info_parser = subparsers.add_parser('info', help='显示数据信息')
    info_parser.add_argument('zarr_path', help='TCP力数据Zarr路径')
    
    # extract命令
    extract_parser = subparsers.add_parser('extract', help='提取Episode数据')
    extract_parser.add_argument('zarr_path', help='TCP力数据Zarr路径')
    extract_parser.add_argument('--episode', type=int, required=True, help='Episode编号')
    extract_parser.add_argument('--output', help='输出文件路径（.npz）')
    
    # visualize命令
    viz_parser = subparsers.add_parser('visualize', help='可视化Episode数据')
    viz_parser.add_argument('zarr_path', help='TCP力数据Zarr路径')
    viz_parser.add_argument('--episode', type=int, required=True, help='Episode编号')
    
    # compare命令
    compare_parser = subparsers.add_parser('compare', help='对比TCP力和replay_buffer')
    compare_parser.add_argument('force_zarr', help='TCP力数据Zarr路径')
    compare_parser.add_argument('replay_zarr', help='replay_buffer Zarr路径')
    
    # clear命令
    clear_parser = subparsers.add_parser('clear', help='清空所有数据')
    clear_parser.add_argument('zarr_path', help='TCP力数据Zarr路径')
    
    args = parser.parse_args()
    
    if args.command == 'info':
        show_info(args.zarr_path)
    elif args.command == 'extract':
        extract_episode(args.zarr_path, args.episode, args.output)
    elif args.command == 'visualize':
        visualize_episode(args.zarr_path, args.episode)
    elif args.command == 'compare':
        compare_with_replay_buffer(args.force_zarr, args.replay_zarr)
    elif args.command == 'clear':
        clear_data(args.zarr_path)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
