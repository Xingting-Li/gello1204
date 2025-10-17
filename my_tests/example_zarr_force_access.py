#!/usr/bin/env python3
"""
示例：如何在Dataset中使用Zarr格式的120Hz TCP力数据（使用episode_ends）

这个示例展示了如何使用和10Hz数据完全一致的方式来访问120Hz力数据
"""

import numpy as np
import zarr
from pathlib import Path


def get_episode_slice(episode_ends, episode_id):
    """
    根据episode_ends计算Episode的切片索引
    
    Args:
        episode_ends: Episode结束索引列表，如 [100, 250, 380, ...]
        episode_id: Episode编号
        
    Returns:
        (start_idx, end_idx): 切片索引
    """
    start_idx = 0 if episode_id == 0 else episode_ends[episode_id - 1]
    end_idx = episode_ends[episode_id]
    return start_idx, end_idx


def demo_access_10hz_data(replay_buffer_path='data/demo_pusht_real/replay_buffer.zarr'):
    """演示如何访问10Hz数据（原有方式）"""
    print("=" * 60)
    print("1️⃣  访问10Hz数据（replay_buffer.zarr）")
    print("=" * 60)
    
    # 打开replay_buffer
    replay_buffer = zarr.open(str(replay_buffer_path), mode='r')
    
    # 获取episode_ends
    episode_ends = replay_buffer.attrs['episode_ends']
    n_episodes = len(episode_ends)
    
    print(f"Total episodes: {n_episodes}")
    print(f"Episode ends: {episode_ends}")
    print()
    
    # 提取Episode 0的数据
    if n_episodes > 0:
        start, end = get_episode_slice(episode_ends, episode_id=0)
        
        # 使用episode_ends进行切片
        episode_0_action = replay_buffer['action'][start:end]
        episode_0_pose = replay_buffer['data']['robot_eef_pose'][start:end]
        
        print(f"✅ Episode 0: [{start}:{end}]")
        print(f"   Action shape: {episode_0_action.shape}")
        print(f"   Pose shape: {episode_0_pose.shape}")
    print()


def demo_access_120hz_data(force_zarr_path='tcp_force_data.zarr'):
    """演示如何访问120Hz力数据（新方式，和10Hz完全一样）"""
    print("=" * 60)
    print("2️⃣  访问120Hz力数据（tcp_force_data.zarr）")
    print("=" * 60)
    
    if not Path(force_zarr_path).exists():
        print(f"❌ {force_zarr_path} 不存在")
        print("   请先运行数据采集程序生成力数据")
        return
    
    # 打开force_data（和打开replay_buffer一模一样）
    force_data = zarr.open(str(force_zarr_path), mode='r')
    
    # 获取episode_ends（和replay_buffer一模一样）
    episode_ends = force_data.attrs['episode_ends']
    n_episodes = len(episode_ends)
    
    print(f"Total episodes: {n_episodes}")
    print(f"Episode ends: {episode_ends}")
    print()
    
    # 提取Episode 0的数据（和replay_buffer一模一样）
    if n_episodes > 0:
        start, end = get_episode_slice(episode_ends, episode_id=0)
        
        # 使用episode_ends进行切片（和replay_buffer一模一样）
        episode_0_force = force_data['tcp_force'][start:end]
        episode_0_timestamp = force_data['timestamp'][start:end]
        
        print(f"✅ Episode 0: [{start}:{end}]")
        print(f"   Force shape: {episode_0_force.shape}")
        print(f"   Timestamp shape: {episode_0_timestamp.shape}")
        print(f"   采样率: {len(episode_0_force) / (episode_0_timestamp[-1] - episode_0_timestamp[0]):.1f} Hz")
    print()


def demo_combined_dataset():
    """演示如何在Dataset中同时使用10Hz和120Hz数据"""
    print("=" * 60)
    print("3️⃣  组合使用10Hz和120Hz数据")
    print("=" * 60)
    
    replay_buffer_path = 'data/demo_pusht_real/replay_buffer.zarr'
    force_zarr_path = 'tcp_force_data.zarr'
    
    if not Path(replay_buffer_path).exists():
        print(f"❌ {replay_buffer_path} 不存在")
        return
    
    if not Path(force_zarr_path).exists():
        print(f"❌ {force_zarr_path} 不存在")
        return
    
    # 打开两个数据源
    replay_buffer = zarr.open(str(replay_buffer_path), mode='r')
    force_data = zarr.open(str(force_zarr_path), mode='r')
    
    # 获取episode_ends
    replay_episode_ends = replay_buffer.attrs['episode_ends']
    force_episode_ends = force_data.attrs['episode_ends']
    
    episode_id = 0
    
    # 提取10Hz数据（完全相同的方式）
    start_10hz, end_10hz = get_episode_slice(replay_episode_ends, episode_id)
    action = replay_buffer['action'][start_10hz:end_10hz]
    pose = replay_buffer['data']['robot_eef_pose'][start_10hz:end_10hz]
    
    # 提取120Hz力数据（完全相同的方式）
    start_120hz, end_120hz = get_episode_slice(force_episode_ends, episode_id)
    tcp_force = force_data['tcp_force'][start_120hz:end_120hz]
    force_timestamp = force_data['timestamp'][start_120hz:end_120hz]
    
    print(f"Episode {episode_id}:")
    print(f"  10Hz数据: {len(action)} samples")
    print(f"  120Hz力数据: {len(tcp_force)} samples")
    print(f"  比率: {len(tcp_force) / len(action):.1f}x")
    print()
    
    print("💡 关键点：")
    print("  ✅ 两种数据使用完全相同的访问方式")
    print("  ✅ 都使用episode_ends进行切片")
    print("  ✅ 都是连续存储，高效访问")
    print("  ✅ 不需要按episode_id过滤，直接切片即可")
    print()


def demo_training_code_example():
    """演示训练代码中如何使用"""
    print("=" * 60)
    print("4️⃣  训练代码示例")
    print("=" * 60)
    
    print("""
class ForceEnhancedDataset:
    def __init__(self, replay_zarr_path, force_zarr_path):
        # 打开数据源
        self.replay_buffer = zarr.open(replay_zarr_path, 'r')
        self.force_data = zarr.open(force_zarr_path, 'r')
        
        # 获取episode_ends（两者使用方式完全一样）
        self.replay_episode_ends = self.replay_buffer.attrs['episode_ends']
        self.force_episode_ends = self.force_data.attrs['episode_ends']
        
        self.n_episodes = len(self.replay_episode_ends)
    
    def get_episode(self, episode_id):
        # 提取10Hz数据（使用episode_ends切片）
        start_10hz, end_10hz = get_episode_slice(
            self.replay_episode_ends, episode_id
        )
        action = self.replay_buffer['action'][start_10hz:end_10hz]
        pose = self.replay_buffer['data']['robot_eef_pose'][start_10hz:end_10hz]
        
        # 提取120Hz力数据（使用episode_ends切片，完全相同）
        start_120hz, end_120hz = get_episode_slice(
            self.force_episode_ends, episode_id
        )
        tcp_force = self.force_data['tcp_force'][start_120hz:end_120hz]
        
        return {
            'action': action,
            'pose': pose,
            'tcp_force': tcp_force
        }
    
    def __getitem__(self, idx):
        # 在训练时，sampler会自动处理episode切片
        # 你只需要确保force_data也按episode_ends组织即可
        ...
    """)
    
    print("\n✅ 关键优势：")
    print("  1. 访问速度快 - 直接切片，不需要遍历过滤")
    print("  2. 代码简洁 - 10Hz和120Hz使用完全相同的逻辑")
    print("  3. 内存高效 - Zarr支持按需加载")
    print("  4. 扩展性好 - 可以轻松添加更多高频数据")
    print()


def main():
    print("\n" + "🚀" * 30)
    print("Zarr格式力数据访问示例")
    print("🚀" * 30 + "\n")
    
    # demo_access_10hz_data()
    demo_access_120hz_data()
    # demo_combined_dataset()
    demo_training_code_example()
    
    print("=" * 60)
    print("📝 总结")
    print("=" * 60)
    print("""
原来的方式（JSON + episode_id字段）：
  ❌ 需要遍历整个列表过滤episode_id
  ❌ 访问速度慢
  ❌ 代码逻辑和10Hz数据不一致

新的方式（Zarr + episode_ends）：
  ✅ 直接切片，访问速度快
  ✅ 和10Hz数据使用完全相同的方式
  ✅ 代码简洁，易于维护
  ✅ 内存效率高，支持大规模数据

使用方法：
  1. 数据采集时：robot.end_episode()会自动更新episode_ends
  2. 数据访问时：force_data['tcp_force'][start:end]（和replay_buffer一样）
  3. 训练代码中：使用get_episode_slice()计算索引
    """)
    print("=" * 60)


if __name__ == '__main__':
    main()
