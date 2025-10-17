#!/usr/bin/env python3
"""
查看采集的数据内容
"""
import sys
import zarr
import numpy as np
from pathlib import Path

def check_replay_buffer(data_dir):
    """检查主replay buffer数据"""
    zarr_path = Path(data_dir) / 'replay_buffer.zarr'
    
    if not zarr_path.exists():
        print("❌ 未找到 replay_buffer.zarr")
        return
    
    print("=" * 60)
    print("📦 Replay Buffer 数据 (10Hz)")
    print("=" * 60)
    
    root = zarr.open(str(zarr_path), 'r')
    
    # 显示所有键
    print("\n可用的数据键:")
    for key in sorted(root.keys()):
        print("  - {}".format(key))
    
    # 显示元数据
    if 'meta' in root.attrs:
        print("\n📋 元数据:")
        for k, v in root.attrs['meta'].items():
            print("  {}: {}".format(k, v))
    
    # 显示episode信息
    if 'episode_ends' in root['meta']:
        episode_ends = root['meta']['episode_ends'][:]
        n_episodes = len(episode_ends)
        print("\n📊 Episode 统计:")
        print("  总Episodes: {}".format(n_episodes))
        
        for i in range(n_episodes):
            start = 0 if i == 0 else episode_ends[i-1]
            end = episode_ends[i]
            length = end - start
            duration = length / 10.0  # 10Hz
            print("  Episode {}: {} 帧 ({:.1f}秒)".format(i, length, duration))
    
    # 显示各传感器数据形状
    print("\n📸 数据形状:")
    for key in sorted(root.keys()):
        if key != 'meta':
            data = root[key]
            if hasattr(data, 'shape'):
                print("  {}: {}".format(key, data.shape))
                # 显示示例数据
                if key.startswith('camera_'):
                    print("    (N, H, W, C) - 相机图像")
                elif key == 'robot_eef_pose':
                    print("    前3个值: {}".format(data[0][:3] if len(data) > 0 else 'N/A'))
                elif key == 'robot_joint':
                    print("    前3个关节: {}".format(data[0][:3] if len(data) > 0 else 'N/A'))
                elif key.startswith('tactile_'):
                    if 'diff' in key:
                        print("    (N, H, W, C) - 触觉差分图像")
                    elif 'force' in key:
                        print("    (N, 6) - 触觉力向量")

def check_tcp_force(data_dir):
    """检查TCP force高频数据"""
    zarr_path = Path(data_dir) / 'tcp_force' / 'tcp_force_data.zarr'
    
    if not zarr_path.exists():
        print("\n❌ 未找到 tcp_force_data.zarr")
        return
    
    print("\n" + "=" * 60)
    print("⚡ TCP Force 数据 (高频)")
    print("=" * 60)
    
    root = zarr.open(str(zarr_path), 'r')
    
    # 显示所有键
    print("\n可用的数据键:")
    for key in sorted(root.keys()):
        print("  - {}".format(key))
    
    # 显示数据形状和统计
    if 'tcp_force' in root:
        force_data = root['tcp_force'][:]
        timestamp_data = root['timestamp'][:]
        
        print("\n📊 TCP Force 统计:")
        print("  总样本数: {}".format(len(force_data)))
        
        if len(timestamp_data) > 1:
            duration = timestamp_data[-1] - timestamp_data[0]
            freq = len(force_data) / duration if duration > 0 else 0
            print("  持续时间: {:.2f}秒".format(duration))
            print("  实际频率: {:.1f}Hz".format(freq))
        
        print("\n  力/力矩范围 (Fx, Fy, Fz, Mx, My, Mz):")
        for i, label in enumerate(['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']):
            values = force_data[:, i]
            print("    {}: min={:.2f}, max={:.2f}, mean={:.2f}".format(
                label, np.min(values), np.max(values), np.mean(values)))
    
    # 检查episode_ends
    if 'episode_ends' in root:
        episode_ends = root['episode_ends'][:]
        print("\n  Episode切分点: {}".format(episode_ends))
        print("  总Episodes: {}".format(len(episode_ends)))

def check_videos(data_dir):
    """检查视频文件"""
    video_dir = Path(data_dir) / 'videos'
    
    if not video_dir.exists():
        print("\n❌ 未找到 videos 目录")
        return
    
    print("\n" + "=" * 60)
    print("🎥 视频文件")
    print("=" * 60)
    
    video_files = sorted(video_dir.glob('*.mp4'))
    
    if not video_files:
        print("\n  未找到视频文件")
        return
    
    print("\n  找到 {} 个视频:".format(len(video_files)))
    for vf in video_files:
        size_mb = vf.stat().st_size / (1024 * 1024)
        print("    {} ({:.1f} MB)".format(vf.name, size_mb))

def main():
    if len(sys.argv) < 2:
        print("用法: python check_collected_data.py <data_directory>")
        print("示例: python check_collected_data.py demo_data")
        sys.exit(1)
    
    data_dir = sys.argv[1]
    
    if not Path(data_dir).exists():
        print("❌ 目录不存在: {}".format(data_dir))
        sys.exit(1)
    
    print("\n检查数据目录: {}".format(data_dir))
    print("")
    
    # 检查各类数据
    check_replay_buffer(data_dir)
    check_tcp_force(data_dir)
    check_videos(data_dir)
    
    print("\n" + "=" * 60)
    print("✅ 数据检查完成")
    print("=" * 60)

if __name__ == '__main__':
    main()
