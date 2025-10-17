#!/usr/bin/env python3
"""
示例：如何在 Dataset 中同时使用 10Hz 数据和 120Hz 力数据

展示了两种数据的不同提取方式：
- 10Hz: 使用 episode_ends 切片连续数组
- 120Hz: 使用 episode_id 字段过滤列表
"""

import numpy as np
import json
import zarr
from typing import Dict, List


class ForceEnhancedDataset:
    """
    结合 10Hz replay_buffer 和 120Hz 力数据的数据集示例
    """
    
    def __init__(self, 
                 zarr_path: str,
                 force_json_path: str):
        """
        Args:
            zarr_path: replay_buffer.zarr 的路径
            force_json_path: tcp_force_data.json 的路径
        """
        # 1. 加载 10Hz 数据（zarr 格式，连续存储）
        self.replay_buffer = zarr.open(zarr_path, 'r')
        self.episode_ends = self.replay_buffer.attrs['episode_ends']
        self.n_episodes = len(self.episode_ends)
        
        # 2. 加载 120Hz 力数据（JSON 格式，带 episode_id 字段）
        with open(force_json_path, 'r') as f:
            self.force_data_list = json.load(f)
        
        # 3. 预处理：按 episode_id 分组（可选，提高查询效率）
        self.force_data_by_episode = self._group_force_by_episode()
        
        print(f"✅ 加载完成:")
        print(f"  - 10Hz 数据: {self.n_episodes} episodes")
        print(f"  - 120Hz 力数据: {len(self.force_data_list)} samples")
    
    def _group_force_by_episode(self) -> Dict[int, List[dict]]:
        """
        将 120Hz 力数据按 episode_id 分组
        这样查询时更快（不用每次都遍历整个列表）
        """
        grouped = {}
        for sample in self.force_data_list:
            ep_id = sample['episode_id']
            if ep_id not in grouped:
                grouped[ep_id] = []
            grouped[ep_id].append(sample)
        return grouped
    
    def get_episode_10hz(self, episode_id: int) -> Dict[str, np.ndarray]:
        """
        方法1: 提取 10Hz 数据（使用 episode_ends 切片）
        
        Args:
            episode_id: Episode 编号
            
        Returns:
            包含该 Episode 所有 10Hz 数据的字典
        """
        # 计算起止索引
        start_idx = 0 if episode_id == 0 else self.episode_ends[episode_id - 1]
        end_idx = self.episode_ends[episode_id]
        
        # 从连续数组中切片
        episode_data = {
            'action': self.replay_buffer['action'][start_idx:end_idx],
            'robot_eef_pose': self.replay_buffer['data']['robot_eef_pose'][start_idx:end_idx],
            'robot_joint': self.replay_buffer['data']['robot_joint'][start_idx:end_idx],
            # ... 其他字段
        }
        
        print(f"📦 Episode {episode_id} (10Hz): [{start_idx}:{end_idx}] = {end_idx - start_idx} samples")
        return episode_data
    
    def get_episode_120hz_forces(self, episode_id: int) -> List[dict]:
        """
        方法2: 提取 120Hz 力数据（使用 episode_id 字段过滤）
        
        Args:
            episode_id: Episode 编号
            
        Returns:
            该 Episode 的所有 120Hz 力采样点列表
        """
        # 方式1: 从预分组的字典中直接获取（推荐，更快）
        forces = self.force_data_by_episode.get(episode_id, [])
        
        # 方式2: 实时过滤（如果没有预分组）
        # forces = [s for s in self.force_data_list if s['episode_id'] == episode_id]
        
        print(f"🔧 Episode {episode_id} (120Hz): {len(forces)} force samples")
        return forces
    
    def get_episode_combined(self, episode_id: int) -> Dict:
        """
        方法3: 同时获取 10Hz 和 120Hz 数据
        """
        data_10hz = self.get_episode_10hz(episode_id)
        forces_120hz = self.get_episode_120hz_forces(episode_id)
        
        # 提取力数据为 numpy 数组
        if forces_120hz:
            force_array = np.array([s['tcp_force'] for s in forces_120hz])
            timestamps_120hz = np.array([s['timestamp'] for s in forces_120hz])
        else:
            force_array = np.zeros((0, 6))
            timestamps_120hz = np.zeros(0)
        
        return {
            '10hz_data': data_10hz,
            '120hz_forces': force_array,
            '120hz_timestamps': timestamps_120hz,
            'n_samples_10hz': len(data_10hz['action']),
            'n_samples_120hz': len(forces_120hz)
        }
    
    def align_force_with_action(self, episode_id: int) -> np.ndarray:
        """
        方法4: 将 120Hz 力数据对齐到 10Hz 的 action 时间点
        
        Returns:
            shape=(n_10hz_samples, 6) 的力数组，与 action 时间对齐
        """
        from scipy.interpolate import interp1d
        
        # 获取数据
        combined = self.get_episode_combined(episode_id)
        
        # 假设 10Hz 数据也有时间戳（或者按固定频率推算）
        n_10hz = combined['n_samples_10hz']
        
        if combined['n_samples_120hz'] == 0:
            # 没有力数据，返回零数组
            return np.zeros((n_10hz, 6))
        
        # 插值对齐（示例：假设时间戳已对齐）
        timestamps_120hz = combined['120hz_timestamps']
        forces_120hz = combined['120hz_forces']
        
        # 创建 10Hz 的时间点（简化示例）
        t_start = timestamps_120hz[0]
        t_end = timestamps_120hz[-1]
        timestamps_10hz = np.linspace(t_start, t_end, n_10hz)
        
        # 对每个维度插值
        aligned_forces = np.zeros((n_10hz, 6))
        for dim in range(6):
            interp_func = interp1d(
                timestamps_120hz, 
                forces_120hz[:, dim],
                kind='linear',
                fill_value='extrapolate'
            )
            aligned_forces[:, dim] = interp_func(timestamps_10hz)
        
        print(f"🔄 对齐后: 10Hz={n_10hz} samples, 120Hz→10Hz aligned")
        return aligned_forces


def demo_usage():
    """演示如何使用两种不同的数据提取方式"""
    
    print("=" * 60)
    print("示例：如何在 Dataset 中使用 10Hz + 120Hz 数据")
    print("=" * 60)
    
    # 初始化数据集（假设文件存在）
    dataset = ForceEnhancedDataset(
        zarr_path='data/demo_pusht_real/replay_buffer.zarr',
        force_json_path='tcp_force_data.json'
    )
    
    print("\n" + "=" * 60)
    print("测试 Episode 0")
    print("=" * 60)
    
    # 方式1: 只获取 10Hz 数据（使用 episode_ends 切片）
    data_10hz = dataset.get_episode_10hz(episode_id=0)
    print(f"✅ 10Hz action shape: {data_10hz['action'].shape}")
    
    # 方式2: 只获取 120Hz 力数据（使用 episode_id 过滤）
    forces_120hz = dataset.get_episode_120hz_forces(episode_id=0)
    print(f"✅ 120Hz 力样本数: {len(forces_120hz)}")
    
    # 方式3: 同时获取两种数据
    combined = dataset.get_episode_combined(episode_id=0)
    print(f"✅ 合并数据: 10Hz={combined['n_samples_10hz']}, 120Hz={combined['n_samples_120hz']}")
    
    # 方式4: 对齐到相同时间点
    aligned_forces = dataset.align_force_with_action(episode_id=0)
    print(f"✅ 对齐后的力数据 shape: {aligned_forces.shape}")
    
    print("\n" + "=" * 60)
    print("关键区别总结")
    print("=" * 60)
    print("10Hz 数据提取:")
    print("  ├─ 存储: 连续数组（zarr）")
    print("  ├─ 标记: episode_ends 属性")
    print("  └─ 提取: 数组切片 data[start:end]")
    print()
    print("120Hz 力数据提取:")
    print("  ├─ 存储: 列表（JSON）")
    print("  ├─ 标记: 每条记录的 episode_id 字段")
    print("  └─ 提取: 列表过滤 [s for s in data if s['episode_id']==x]")
    print("=" * 60)


if __name__ == '__main__':
    try:
        demo_usage()
    except FileNotFoundError as e:
        print(f"\n⚠️  文件未找到: {e}")
        print("\n💡 这是示例代码，请确保以下文件存在:")
        print("   1. data/demo_pusht_real/replay_buffer.zarr")
        print("   2. tcp_force_data.json")
        print("\n📖 你可以参考这个代码结构，在你的实际 dataset.py 中实现类似逻辑")
