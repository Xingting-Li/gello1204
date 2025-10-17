# TCP力数据存储说明（与replay_buffer.zarr一致）

## 📋 概述

120Hz TCP力数据的存储方式**完全模仿**10Hz数据在`replay_buffer.zarr`中的组织方式：
- **连续存储**所有样本
- 每个样本包含`episode_id`字段
- 方便后期按Episode分组和对齐训练

## 🗂️ 数据结构

### JSON格式
```json
[
  {
    "timestamp": 1697456123.456789,
    "tcp_force": [0.5, -1.2, 3.4, 0.01, -0.02, 0.03],
    "episode_id": 0
  },
  {
    "timestamp": 1697456123.465123,
    "tcp_force": [0.6, -1.1, 3.5, 0.02, -0.01, 0.04],
    "episode_id": 0
  },
  ...
  {
    "timestamp": 1697456143.789456,
    "tcp_force": [0.7, -1.0, 3.6, 0.03, 0.00, 0.05],
    "episode_id": 1
  },
  ...
]
```

### 字段说明
- `timestamp`: Unix时间戳（秒，浮点数）
- `tcp_force`: 六维力/力矩 `[Fx, Fy, Fz, Mx, My, Mz]`
- `episode_id`: Episode编号（整数）
  - 正常录制时：0, 1, 2, ...
  - 未录制时（如调试）：-1

## 🔄 与replay_buffer.zarr对比

### replay_buffer.zarr（10Hz）
```python
# 数据组织方式
replay_buffer/
├── data/
│   ├── robot_eef_pose  # shape: (N, 6)
│   ├── robot_tcp_force # shape: (N, 6)  ← 10Hz的TCP力
│   ├── action          # shape: (N, 7)
│   └── ...
└── meta/
    └── episode_ends    # [100, 250, 380, ...]  ← Episode边界

# 访问Episode 1的数据
episode_ends = replay_buffer.meta['episode_ends']
start_idx = episode_ends[0] if i > 0 else 0
end_idx = episode_ends[1]
episode_1_force = replay_buffer.data['robot_tcp_force'][start_idx:end_idx]
```

### tcp_force_data.json（120Hz）
```python
# 数据组织方式
import json
data = json.load(open('tcp_force_data.json'))
# data 是列表: [{...}, {...}, ...]

# 访问Episode 1的数据
episode_1_samples = [s for s in data if s['episode_id'] == 1]
episode_1_force = np.array([s['tcp_force'] for s in episode_1_samples])
```

## 💡 使用场景

### 场景1：查看所有Episode信息
```bash
python manage_tcp_force.py info
```

输出示例：
```
======================================================================
📊 TCP力数据信息
======================================================================
文件路径: ./tcp_force_logs/tcp_force_data.json
总样本数: 15,420
文件大小: 2.35 MB

📁 Episode信息:
  Episode数量: 3
  Episode ID范围: 0 ~ 2

📋 各Episode详情:
  Episode 0: 4,200 样本, 35.00秒, 开始于 2025-10-16 14:35:22
  Episode 1: 6,000 样本, 50.00秒, 开始于 2025-10-16 14:37:15
  Episode 2: 5,220 样本, 43.50秒, 开始于 2025-10-16 14:40:30

⏱️  总体时间信息:
  开始时间: 2025-10-16 14:35:22.456
  结束时间: 2025-10-16 14:43:14.789
  总时长: 472.33 秒 (7.87 分钟)
  平均采样间隔: 8.33 ms
  实际采样频率: 120.0 Hz
======================================================================
```

### 场景2：可视化特定Episode
```bash
# 可视化Episode 1
python manage_tcp_force.py visualize --episode 1
```

### 场景3：提取特定Episode的数据
```bash
python manage_tcp_force.py extract --episode 1 -o episode_1_force.json
```

### 场景4：与replay_buffer.zarr对比
```bash
python manage_tcp_force.py compare \
    --file ./tcp_force_logs/tcp_force_data.json \
    --zarr ./demo_data/replay_buffer.zarr
```

输出示例：
```
======================================================================
🔍 数据对比分析
======================================================================

replay_buffer.zarr:
  Episodes: 3
  总样本数: 450  ← 10Hz采样，每个Episode约150个样本

tcp_force_data.json:
  Episodes: 3
  Episode IDs: [0, 1, 2]
  总样本数: 15,420  ← 120Hz采样，约12倍于10Hz

📊 Episode对比:
  Episode 0: JSON有 4,200 样本 (对应zarr中约350个10Hz样本)
  Episode 1: JSON有 6,000 样本 (对应zarr中约500个10Hz样本)
  Episode 2: JSON有 5,220 样本 (对应zarr中约435个10Hz样本)
======================================================================
```

## 🎯 数据对齐方法

### 方法1：基于Episode ID对齐
```python
import json
import zarr
import numpy as np

# 加载120Hz数据
with open('tcp_force_logs/tcp_force_data.json', 'r') as f:
    tcp_force_data = json.load(f)

# 加载10Hz数据
replay_buffer = zarr.open('demo_data/replay_buffer.zarr', 'r')

# 对齐Episode 1
episode_id = 1

# 获取10Hz数据
episode_ends = replay_buffer.attrs['episode_ends']
start_idx = episode_ends[episode_id-1] if episode_id > 0 else 0
end_idx = episode_ends[episode_id]
force_10hz = replay_buffer['data']['robot_tcp_force'][start_idx:end_idx]
timestamps_10hz = replay_buffer['data']['timestamp'][start_idx:end_idx]

# 获取120Hz数据
force_120hz_samples = [s for s in tcp_force_data if s['episode_id'] == episode_id]
force_120hz = np.array([s['tcp_force'] for s in force_120hz_samples])
timestamps_120hz = np.array([s['timestamp'] for s in force_120hz_samples])

print(f"Episode {episode_id}:")
print(f"  10Hz: {len(force_10hz)} 样本")
print(f"  120Hz: {len(force_120hz)} 样本")
```

### 方法2：基于时间戳插值对齐
```python
from scipy.interpolate import interp1d

# 创建120Hz数据的插值函数
force_interp = interp1d(
    timestamps_120hz, 
    force_120hz, 
    axis=0, 
    kind='linear',
    fill_value='extrapolate'
)

# 在10Hz的时间戳上采样120Hz数据
force_120hz_aligned = force_interp(timestamps_10hz)

# 现在force_120hz_aligned和force_10hz的shape相同
print(f"对齐后shape: {force_120hz_aligned.shape} == {force_10hz.shape}")
```

## 📊 累积行为说明

### 第一次运行
```bash
python my_real_robot_force.py -o ./demo_data -ri 192.168.3.4 --tcp_force_log_dir ./tcp_force_logs
# 按'C'开始录制Episode 0
# 按'S'停止
# 按'Q'退出
```
- 创建`tcp_force_data.json`
- 记录Episode 0的数据

### 第二次运行（继续累积）
```bash
python my_real_robot_force.py -o ./demo_data -ri 192.168.3.4 --tcp_force_log_dir ./tcp_force_logs
# 按'C'开始录制Episode 1
# 按'S'停止
# 按'Q'退出
```
- 加载现有`tcp_force_data.json`
- **追加**Episode 1的数据
- 保存时包含Episode 0和Episode 1

## 🔧 数据管理工具

### 基本命令
```bash
# 查看信息
python manage_tcp_force.py info

# 可视化所有数据
python manage_tcp_force.py visualize

# 可视化特定Episode
python manage_tcp_force.py visualize --episode 1

# 提取Episode
python manage_tcp_force.py extract --episode 1 -o ep1.json

# 归档数据
python manage_tcp_force.py archive

# 清空数据（自动备份）
python manage_tcp_force.py clear

# 与zarr对比
python manage_tcp_force.py compare --zarr ./demo_data/replay_buffer.zarr
```

### Python API
```python
import json
import numpy as np

# 加载数据
with open('tcp_force_logs/tcp_force_data.json', 'r') as f:
    data = json.load(f)

# 按Episode分组
episodes = {}
for sample in data:
    ep_id = sample['episode_id']
    if ep_id not in episodes:
        episodes[ep_id] = []
    episodes[ep_id].append(sample)

# 分析Episode 1
ep1 = episodes[1]
ep1_forces = np.array([s['tcp_force'] for s in ep1])
ep1_times = np.array([s['timestamp'] for s in ep1])

print(f"Episode 1: {len(ep1)} samples")
print(f"Duration: {ep1_times[-1] - ep1_times[0]:.2f}s")
print(f"Mean force: {ep1_forces[:, :3].mean(axis=0)}")
```

## ⚠️ 注意事项

1. **Episode ID一致性**
   - 120Hz数据的episode_id与replay_buffer中的Episode索引**完全对应**
   - Episode 0对应第一个Episode，Episode 1对应第二个，以此类推

2. **时间戳对齐**
   - 120Hz数据和10Hz数据的时间戳来自同一时间源
   - 可以直接使用时间戳进行对齐

3. **未录制状态**
   - 不按'C'键时，episode_id为-1
   - 这些数据通常不用于训练

4. **数据量差异**
   - 120Hz数据量约是10Hz的12倍
   - 注意存储空间和加载时间

## 🎓 训练时使用建议

```python
class ForceDataset:
    def __init__(self, zarr_path, force_json_path):
        # 加载10Hz数据
        self.replay_buffer = zarr.open(zarr_path, 'r')
        
        # 加载120Hz力数据
        with open(force_json_path, 'r') as f:
            force_data = json.load(f)
        
        # 按Episode组织120Hz数据
        self.force_by_episode = {}
        for sample in force_data:
            ep_id = sample['episode_id']
            if ep_id >= 0:  # 只使用录制的数据
                if ep_id not in self.force_by_episode:
                    self.force_by_episode[ep_id] = []
                self.force_by_episode[ep_id].append(sample)
    
    def __getitem__(self, idx):
        # 获取10Hz数据
        obs_10hz = self.replay_buffer['data']['robot_eef_pose'][idx]
        timestamp_10hz = self.replay_buffer['data']['timestamp'][idx]
        
        # 找到对应的Episode
        episode_id = self._get_episode_id(idx)
        
        # 获取对应时间的120Hz力数据（插值）
        force_120hz = self._get_force_at_time(episode_id, timestamp_10hz)
        
        return {
            'obs': obs_10hz,
            'force_high_freq': force_120hz
        }
```

## 📚 相关文档

- `FORCE_CURRENT_USAGE.md` - 力传感器和电流总览
- `MANAGE_TCP_FORCE_GUIDE.md` - 管理工具快速指南
- `README.md` - 项目主文档

---

**Created**: 2025-10-16  
**Version**: 2.0（与replay_buffer格式一致）  
**Author**: GitHub Copilot
