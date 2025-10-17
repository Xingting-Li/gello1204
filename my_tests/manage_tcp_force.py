#!/usr/bin/env python3
"""
TCP力数据管理工具
用于查看、分析和管理累积的TCP力数据（与replay_buffer.zarr格式保持一致）
数据格式：连续存储所有样本，每个样本包含episode_id字段
"""

import json
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt


def load_tcp_force_data(file_path):
    """加载TCP力数据"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # 确保是列表格式
    if not isinstance(data, list):
        raise ValueError(f"数据格式错误：期望列表，得到{type(data)}")
    
    return data


def get_episode_boundaries(data):
    """获取Episode边界（类似replay_buffer的episode_ends）"""
    if not data:
        return []
    
    episode_ends = []
    current_ep = data[0].get('episode_id', -1)
    
    for i, sample in enumerate(data):
        ep_id = sample.get('episode_id', -1)
        if ep_id != current_ep:
            episode_ends.append(i)
            current_ep = ep_id
    
    episode_ends.append(len(data))  # 添加最后一个边界
    return episode_ends


def show_info(file_path):
    """显示数据信息"""
    data = load_tcp_force_data(file_path)
    
    if not data:
        print("数据文件为空")
        return
    
    timestamps = np.array([entry['timestamp'] for entry in data])
    forces = np.array([entry['tcp_force'] for entry in data])
    episode_ids = np.array([entry.get('episode_id', -1) for entry in data])
    
    # 基本信息
    print("=" * 70)
    print("📊 TCP力数据信息")
    print("=" * 70)
    print(f"文件路径: {file_path}")
    print(f"总样本数: {len(data):,}")
    print(f"文件大小: {Path(file_path).stat().st_size / 1024 / 1024:.2f} MB")
    
    # Episode信息
    unique_episodes = np.unique(episode_ids)
    print(f"\n📁 Episode信息:")
    print(f"  Episode数量: {len(unique_episodes)}")
    print(f"  Episode ID范围: {unique_episodes.min()} ~ {unique_episodes.max()}")
    
    # 每个Episode的详细信息
    print(f"\n📋 各Episode详情:")
    for ep_id in sorted(unique_episodes):
        ep_mask = episode_ids == ep_id
        ep_samples = np.sum(ep_mask)
        ep_timestamps = timestamps[ep_mask]
        
        if len(ep_timestamps) > 0:
            ep_duration = ep_timestamps[-1] - ep_timestamps[0] if len(ep_timestamps) > 1 else 0
            ep_start = datetime.fromtimestamp(ep_timestamps[0])
            print(f"  Episode {ep_id}: {ep_samples:,} 样本, {ep_duration:.2f}秒, 开始于 {ep_start.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 时间信息
    print("\n⏱️  总体时间信息:")
    start_time = datetime.fromtimestamp(timestamps[0])
    end_time = datetime.fromtimestamp(timestamps[-1])
    duration = timestamps[-1] - timestamps[0]
    print(f"  开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
    print(f"  结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
    print(f"  总时长: {duration:.2f} 秒 ({duration/60:.2f} 分钟)")
    
    # 采样率
    time_diffs = np.diff(timestamps)
    avg_interval = np.mean(time_diffs[time_diffs < 1.0])  # 排除Episode间隔
    actual_freq = 1.0 / avg_interval if avg_interval > 0 else 0
    print(f"  平均采样间隔: {avg_interval*1000:.2f} ms")
    print(f"  实际采样频率: {actual_freq:.1f} Hz")
    
    # 力统计
    print("\n💪 力数据统计:")
    force_xyz = forces[:, :3]
    torque_xyz = forces[:, 3:]
    print(f"  力 (Fx, Fy, Fz):")
    print(f"    范围: [{force_xyz.min():.2f}, {force_xyz.max():.2f}] N")
    print(f"    平均: [{force_xyz.mean(axis=0)[0]:.2f}, {force_xyz.mean(axis=0)[1]:.2f}, {force_xyz.mean(axis=0)[2]:.2f}] N")
    print(f"    标准差: [{force_xyz.std(axis=0)[0]:.2f}, {force_xyz.std(axis=0)[1]:.2f}, {force_xyz.std(axis=0)[2]:.2f}] N")
    
    print(f"  力矩 (Mx, My, Mz):")
    print(f"    范围: [{torque_xyz.min():.2f}, {torque_xyz.max():.2f}] Nm")
    print(f"    平均: [{torque_xyz.mean(axis=0)[0]:.2f}, {torque_xyz.mean(axis=0)[1]:.2f}, {torque_xyz.mean(axis=0)[2]:.2f}] Nm")
    print(f"    标准差: [{torque_xyz.std(axis=0)[0]:.2f}, {torque_xyz.std(axis=0)[1]:.2f}, {torque_xyz.std(axis=0)[2]:.2f}] Nm")
    
    print("=" * 70)


def visualize(file_path, output_path=None, episode_id=None):
    """可视化TCP力数据"""
    data = load_tcp_force_data(file_path)
    
    if not data:
        print("数据文件为空，无法可视化")
        return
    
    # 提取数据
    timestamps = np.array([entry['timestamp'] for entry in data])
    forces = np.array([entry['tcp_force'] for entry in data])
    episode_ids = np.array([entry.get('episode_id', -1) for entry in data])
    
    # 如果指定了episode_id，只可视化该Episode
    if episode_id is not None:
        mask = episode_ids == episode_id
        if not np.any(mask):
            print(f"❌ Episode {episode_id} 不存在")
            return
        timestamps = timestamps[mask]
        forces = forces[mask]
        episode_ids = episode_ids[mask]
        title_suffix = f" - Episode {episode_id}"
    else:
        title_suffix = ""
    
    # 转换为相对时间
    time_rel = timestamps - timestamps[0]
    
    # 识别Episode边界
    episode_changes = np.where(np.diff(episode_ids) != 0)[0] + 1
    
    # 创建图表
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # 力 (Fx, Fy, Fz)
    axes[0].plot(time_rel, forces[:, 0], label='Fx', alpha=0.7, linewidth=0.5)
    axes[0].plot(time_rel, forces[:, 1], label='Fy', alpha=0.7, linewidth=0.5)
    axes[0].plot(time_rel, forces[:, 2], label='Fz', alpha=0.7, linewidth=0.5)
    
    # 标记Episode边界
    for idx in episode_changes:
        axes[0].axvline(x=time_rel[idx], color='red', linestyle='--', alpha=0.5, linewidth=1)
    
    axes[0].set_xlabel('Time (s)', fontsize=12)
    axes[0].set_ylabel('Force (N)', fontsize=12)
    axes[0].legend(fontsize=10)
    n_episodes = len(np.unique(episode_ids))
    axes[0].set_title(f'TCP Force - {n_episodes} Episodes{title_suffix}', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # 力矩 (Mx, My, Mz)
    axes[1].plot(time_rel, forces[:, 3], label='Mx', alpha=0.7, linewidth=0.5)
    axes[1].plot(time_rel, forces[:, 4], label='My', alpha=0.7, linewidth=0.5)
    axes[1].plot(time_rel, forces[:, 5], label='Mz', alpha=0.7, linewidth=0.5)
    
    # 标记Episode边界
    for idx in episode_changes:
        axes[1].axvline(x=time_rel[idx], color='red', linestyle='--', alpha=0.5, linewidth=1)
    
    axes[1].set_xlabel('Time (s)', fontsize=12)
    axes[1].set_ylabel('Torque (Nm)', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].set_title(f'TCP Torque - Total: {len(data):,} samples{title_suffix}', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ 可视化已保存到: {output_path}")
    else:
        if episode_id is not None:
            default_output = Path(file_path).parent / f"tcp_force_ep{episode_id}_visualization.png"
        else:
            default_output = Path(file_path).parent / "tcp_force_visualization.png"
        plt.savefig(default_output, dpi=150, bbox_inches='tight')
        print(f"✅ 可视化已保存到: {default_output}")
    
    plt.close()


def archive(file_path, archive_dir=None):
    """归档当前数据"""
    file_path = Path(file_path)
    
    if not file_path.exists():
        print(f"❌ 文件不存在: {file_path}")
        return
    
    # 确定归档目录
    if archive_dir is None:
        archive_dir = file_path.parent / "archive"
    else:
        archive_dir = Path(archive_dir)
    
    archive_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成归档文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_name = f"tcp_force_data_archive_{timestamp}.json"
    archive_path = archive_dir / archive_name
    
    # 复制文件
    import shutil
    shutil.copy2(file_path, archive_path)
    
    data = load_tcp_force_data(archive_path)
    
    print(f"✅ 数据已归档到: {archive_path}")
    print(f"   原文件保持不变")
    print(f"   归档样本数: {len(data):,}")
    
    # 统计Episode数量
    episode_ids = set(sample.get('episode_id', -1) for sample in data)
    print(f"   归档Episodes: {len(episode_ids)}")
    print(f"   归档文件大小: {archive_path.stat().st_size / 1024 / 1024:.2f} MB")


def clear(file_path, backup=True):
    """清空数据（可选备份）"""
    file_path = Path(file_path)
    
    if not file_path.exists():
        print(f"❌ 文件不存在: {file_path}")
        return
    
    if backup:
        # 先备份
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = file_path.parent / f"tcp_force_data_backup_{timestamp}.json"
        import shutil
        shutil.copy2(file_path, backup_path)
        print(f"✅ 已备份到: {backup_path}")
    
    # 清空文件（写入空数组）
    with open(file_path, 'w') as f:
        json.dump([], f)
    
    print(f"✅ 数据已清空: {file_path}")


def extract_episode(file_path, episode_id, output_path=None):
    """提取特定Episode的数据"""
    data = load_tcp_force_data(file_path)
    
    if not data:
        print("数据文件为空")
        return
    
    # 提取指定Episode的数据
    episode_data = [sample for sample in data if sample.get('episode_id', -1) == episode_id]
    
    if not episode_data:
        # 显示可用的Episode
        episode_ids = sorted(set(sample.get('episode_id', -1) for sample in data))
        print(f"❌ Episode {episode_id} 不存在")
        print(f"可用Episodes: {episode_ids}")
        return
    
    if output_path is None:
        output_path = Path(file_path).parent / f"tcp_force_episode_{episode_id}.json"
    else:
        output_path = Path(output_path)
    
    # 保存提取的数据
    with open(output_path, 'w') as f:
        json.dump(episode_data, f, indent=2)
    
    print(f"✅ Episode {episode_id} 已提取到: {output_path}")
    print(f"   样本数: {len(episode_data):,}")
    
    if episode_data:
        timestamps = np.array([s['timestamp'] for s in episode_data])
        duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0
        print(f"   时长: {duration:.2f} 秒")


def compare_with_zarr(file_path, zarr_path):
    """与replay_buffer.zarr对比，检查数据一致性"""
    try:
        import zarr
    except ImportError:
        print("❌ 需要安装zarr库: pip install zarr")
        return
    
    # 加载JSON数据
    json_data = load_tcp_force_data(file_path)
    if not json_data:
        print("JSON数据为空")
        return
    
    # 加载zarr数据
    try:
        replay_buffer = zarr.open(zarr_path, mode='r')
    except Exception as e:
        print(f"❌ 无法打开zarr文件: {e}")
        return
    
    print("=" * 70)
    print("🔍 数据对比分析")
    print("=" * 70)
    
    # 获取zarr中的Episode信息
    if 'episode_ends' in replay_buffer.attrs:
        episode_ends = replay_buffer.attrs['episode_ends']
        n_zarr_episodes = len(episode_ends)
        print(f"\nreplay_buffer.zarr:")
        print(f"  Episodes: {n_zarr_episodes}")
        print(f"  总样本数: {episode_ends[-1] if len(episode_ends) > 0 else 0}")
    
    # 获取JSON中的Episode信息
    episode_ids = [sample.get('episode_id', -1) for sample in json_data]
    unique_episodes = sorted(set(episode_ids))
    print(f"\ntcp_force_data.json:")
    print(f"  Episodes: {len(unique_episodes)}")
    print(f"  Episode IDs: {unique_episodes}")
    print(f"  总样本数: {len(json_data):,}")
    
    # 对比每个Episode的样本数
    print(f"\n📊 Episode对比:")
    for ep_id in unique_episodes:
        json_samples = sum(1 for x in episode_ids if x == ep_id)
        print(f"  Episode {ep_id}: JSON有 {json_samples:,} 样本")
    
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='TCP力数据管理工具（与replay_buffer.zarr格式保持一致）',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='子命令')
    
    # info命令
    info_parser = subparsers.add_parser('info', help='显示数据信息')
    info_parser.add_argument('--file', '-f', default='./tcp_force_logs/tcp_force_data.json',
                            help='TCP力数据文件路径')
    
    # visualize命令
    vis_parser = subparsers.add_parser('visualize', help='可视化数据')
    vis_parser.add_argument('--file', '-f', default='./tcp_force_logs/tcp_force_data.json',
                           help='TCP力数据文件路径')
    vis_parser.add_argument('--output', '-o', help='输出图片路径')
    vis_parser.add_argument('--episode', '-e', type=int, help='只可视化特定Episode')
    
    # archive命令
    archive_parser = subparsers.add_parser('archive', help='归档数据')
    archive_parser.add_argument('--file', '-f', default='./tcp_force_logs/tcp_force_data.json',
                               help='TCP力数据文件路径')
    archive_parser.add_argument('--archive-dir', help='归档目录')
    
    # clear命令
    clear_parser = subparsers.add_parser('clear', help='清空数据')
    clear_parser.add_argument('--file', '-f', default='./tcp_force_logs/tcp_force_data.json',
                             help='TCP力数据文件路径')
    clear_parser.add_argument('--no-backup', action='store_true', help='不备份')
    
    # extract命令
    extract_parser = subparsers.add_parser('extract', help='提取特定Episode')
    extract_parser.add_argument('--file', '-f', default='./tcp_force_logs/tcp_force_data.json',
                               help='TCP力数据文件路径')
    extract_parser.add_argument('--episode', '-e', type=int, required=True, help='Episode ID')
    extract_parser.add_argument('--output', '-o', help='输出文件路径')
    
    # compare命令
    compare_parser = subparsers.add_parser('compare', help='与replay_buffer.zarr对比')
    compare_parser.add_argument('--file', '-f', default='./tcp_force_logs/tcp_force_data.json',
                               help='TCP力数据文件路径')
    compare_parser.add_argument('--zarr', '-z', required=True, help='replay_buffer.zarr路径')
    
    args = parser.parse_args()
    
    if args.command == 'info':
        show_info(args.file)
    elif args.command == 'visualize':
        visualize(args.file, args.output, args.episode if hasattr(args, 'episode') else None)
    elif args.command == 'archive':
        archive(args.file, args.archive_dir if hasattr(args, 'archive_dir') else None)
    elif args.command == 'clear':
        clear(args.file, backup=not args.no_backup)
    elif args.command == 'extract':
        extract_episode(args.file, args.episode, args.output if hasattr(args, 'output') else None)
    elif args.command == 'compare':
        compare_with_zarr(args.file, args.zarr)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
