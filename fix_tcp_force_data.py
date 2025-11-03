#!/usr/bin/env python3
"""
修复现有TCP force数据的episode_ends，确保所有数据都被正确记录
"""
import sys
import zarr
import numpy as np
from pathlib import Path

def fix_tcp_force_episode_ends_data(data_dir):
    """修复TCP force数据的episode_ends"""
    data_dir = Path(data_dir)

    # 检查TCP force数据
    tcp_force_path = data_dir / 'tcp_force' / 'tcp_force_data.zarr'
    if not tcp_force_path.exists():
        print(f"❌ 未找到 TCP force数据: {tcp_force_path}")
        return False

    tcp_root = zarr.open(str(tcp_force_path), 'r+')
    total_samples = len(tcp_root['tcp_force'])
    current_episode_ends = tcp_root.attrs.get('episode_ends', [])

    print(f"当前TCP force数据: {total_samples} 个样本")
    print(f"当前episode_ends: {current_episode_ends}")

    # 简单修复：将所有TCP force数据标记为属于最后一个episode
    # 这是因为在程序中断时，最后一个episode的数据没有被正确记录
    if not current_episode_ends:
        # 如果没有任何episode_ends，创建它
        tcp_root.attrs['episode_ends'] = [total_samples]
        print(f"✅ 创建了新的episode_ends: {[total_samples]}")
    elif current_episode_ends[-1] < total_samples:
        # 如果最后一个episode_end小于总样本数，更新它
        current_episode_ends[-1] = total_samples
        tcp_root.attrs['episode_ends'] = current_episode_ends
        print(f"✅ 更新了episode_ends: {current_episode_ends}")
    else:
        print("✅ TCP force episode_ends已经是正确的")

    return True

def main():
    if len(sys.argv) < 2:
        print("用法: python fix_tcp_force_data.py <数据目录>")
        print("示例: python fix_tcp_force_data.py demo_data_test_3")
        sys.exit(1)

    data_dir = sys.argv[1]
    if fix_tcp_force_episode_ends_data(data_dir):
        print("✅ TCP force数据修复完成")
    else:
        print("❌ TCP force数据修复失败")
        sys.exit(1)

if __name__ == '__main__':
    main()