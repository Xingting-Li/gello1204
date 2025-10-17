# TCP力数据收集系统 - 完整说明

## 📋 系统概览

该系统实现了**双频率TCP力数据收集**：
- **10Hz**：存储在`replay_buffer.zarr`中（与其他观测数据一起）
- **120Hz**：存储在`tcp_force_data.json`中（独立高频记录）

两种数据采用**相同的组织方式**（连续存储+Episode标记），方便对齐和训练。

---

## 🎯 核心特性

### 1. 双频率存储
| 频率 | 文件 | 内容 | 用途 |
|------|------|------|------|
| 10Hz | replay_buffer.zarr | 视觉+机器人状态+TCP力 | 标准训练数据 |
| 120Hz | tcp_force_data.json | TCP力（高频） | 高频力分析/训练 |

### 2. Episode管理
- ✅ 自动递增Episode ID (0, 1, 2, ...)
- ✅ 每个样本包含episode_id字段
- ✅ 与replay_buffer的Episode完全对应

### 3. 累积存储
- ✅ 程序重启后继续追加
- ✅ 自动加载已有数据
- ✅ 兼容旧格式（自动转换）

---

## 🚀 快速开始

### 1. 数据采集
```bash
python my_real_robot_force.py \
    -o ./demo_data \
    -ri 192.168.3.4 \
    --tcp_force_log_dir ./tcp_force_logs
```

**操作流程**：
1. 程序启动后等待
2. 按`C`键开始录制Episode 0
3. 演示任务
4. 按`S`键停止录制
5. 按`C`键开始录制Episode 1
6. 继续演示
7. 按`S`键停止
8. 按`Q`键退出

**生成的文件**：
```
demo_data/
├── replay_buffer.zarr/        # 10Hz数据
│   ├── data/
│   │   ├── timestamp
│   │   ├── robot_eef_pose
│   │   ├── robot_tcp_force    ← 10Hz TCP力
│   │   ├── action
│   │   └── ...
│   └── meta/
│       └── episode_ends: [100, 250, ...]
└── videos/
    ├── 0/
    └── 1/

tcp_force_logs/
└── tcp_force_data.json         # 120Hz TCP力数据
    [
      {timestamp, tcp_force, episode_id: 0},
      {timestamp, tcp_force, episode_id: 0},
      ...
      {timestamp, tcp_force, episode_id: 1},
      ...
    ]
```

### 2. 查看数据
```bash
# 查看120Hz力数据信息
python manage_tcp_force.py info

# 输出示例：
# ======================================================================
# 📊 TCP力数据信息
# ======================================================================
# 文件路径: ./tcp_force_logs/tcp_force_data.json
# 总样本数: 10,200
# 
# 📁 Episode信息:
#   Episode数量: 2
#   Episode ID范围: 0 ~ 1
# 
# 📋 各Episode详情:
#   Episode 0: 4,200 样本, 35.00秒, 开始于 2025-10-16 14:35:22
#   Episode 1: 6,000 样本, 50.00秒, 开始于 2025-10-16 14:37:15
# ======================================================================
```

### 3. 可视化
```bash
# 可视化所有Episode
python manage_tcp_force.py visualize

# 只可视化Episode 0
python manage_tcp_force.py visualize --episode 0
```

### 4. 数据对齐
```bash
# 对齐10Hz和120Hz数据
python align_force_data.py \
    --zarr ./demo_data/replay_buffer.zarr \
    --force-json ./tcp_force_logs/tcp_force_data.json \
    --episode 0 \
    --output ./aligned_ep0.npz

# 生成：
# - aligned_ep0.npz: 对齐后的数据（包含10Hz和120Hz）
# - aligned_ep0.png: 可视化对比图
```

---

## 📊 数据格式详解

### replay_buffer.zarr结构
```python
import zarr
rb = zarr.open('./demo_data/replay_buffer.zarr', 'r')

# Episode边界
episode_ends = rb.attrs['episode_ends']  # [100, 250, 380, ...]

# Episode 0的数据
ep0_start = 0
ep0_end = episode_ends[0]  # 100
ep0_data = {
    'timestamp': rb['data']['timestamp'][ep0_start:ep0_end],
    'robot_tcp_force': rb['data']['robot_tcp_force'][ep0_start:ep0_end],  # 10Hz
    'robot_eef_pose': rb['data']['robot_eef_pose'][ep0_start:ep0_end],
    'action': rb['data']['action'][ep0_start:ep0_end],
}
```

### tcp_force_data.json结构
```python
import json
with open('./tcp_force_logs/tcp_force_data.json', 'r') as f:
    force_data = json.load(f)

# 数据是列表
# force_data = [
#     {"timestamp": 1697456123.456, "tcp_force": [Fx,Fy,Fz,Mx,My,Mz], "episode_id": 0},
#     {"timestamp": 1697456123.464, "tcp_force": [...], "episode_id": 0},
#     ...
# ]

# 提取Episode 0的数据
ep0_samples = [s for s in force_data if s['episode_id'] == 0]
ep0_forces = np.array([s['tcp_force'] for s in ep0_samples])
ep0_timestamps = np.array([s['timestamp'] for s in ep0_samples])

print(f"Episode 0: {len(ep0_samples)} samples, {ep0_timestamps[-1] - ep0_timestamps[0]:.2f}s")
```

---

## 🛠️ 数据管理工具

### manage_tcp_force.py

#### 1. info - 显示信息
```bash
python manage_tcp_force.py info [--file PATH]
```
显示：Episode数量、各Episode样本数、时长、采样率、力统计等

#### 2. visualize - 可视化
```bash
python manage_tcp_force.py visualize [--file PATH] [--output PATH] [--episode N]
```
生成力和力矩的时序图，红线标记Episode边界

#### 3. extract - 提取Episode
```bash
python manage_tcp_force.py extract --episode 1 [--file PATH] [--output PATH]
```
提取特定Episode的数据到独立JSON文件

#### 4. compare - 与zarr对比
```bash
python manage_tcp_force.py compare --zarr ZARR_PATH [--file PATH]
```
对比两个数据源的Episode数量和样本数

#### 5. archive - 归档数据
```bash
python manage_tcp_force.py archive [--file PATH] [--archive-dir DIR]
```
创建带时间戳的备份（原文件保持不变）

#### 6. clear - 清空数据
```bash
python manage_tcp_force.py clear [--file PATH] [--no-backup]
```
清空数据文件（默认先备份）

---

## 🎓 训练时使用

### 基础用法
```python
import json
import zarr
import numpy as np
from scipy.interpolate import interp1d

class ForceDataset:
    def __init__(self, zarr_path, force_json_path):
        # 加载10Hz数据
        self.rb = zarr.open(zarr_path, 'r')
        self.episode_ends = self.rb.attrs['episode_ends']
        
        # 加载120Hz力数据
        with open(force_json_path, 'r') as f:
            force_data = json.load(f)
        
        # 按Episode组织
        self.force_by_ep = {}
        for sample in force_data:
            ep_id = sample['episode_id']
            if ep_id >= 0:  # 只使用录制的数据
                self.force_by_ep.setdefault(ep_id, []).append(sample)
    
    def get_episode(self, episode_id):
        """获取对齐后的Episode数据"""
        # 获取10Hz数据
        start_idx = self.episode_ends[episode_id-1] if episode_id > 0 else 0
        end_idx = self.episode_ends[episode_id]
        
        data_10hz = {
            'timestamp': self.rb['data']['timestamp'][start_idx:end_idx],
            'obs': self.rb['data']['robot_eef_pose'][start_idx:end_idx],
            'action': self.rb['data']['action'][start_idx:end_idx],
        }
        
        # 获取120Hz力数据
        force_samples = self.force_by_ep[episode_id]
        timestamps_120hz = np.array([s['timestamp'] for s in force_samples])
        forces_120hz = np.array([s['tcp_force'] for s in force_samples])
        
        # 插值到10Hz时间戳
        force_interp = interp1d(
            timestamps_120hz, forces_120hz, 
            axis=0, kind='linear'
        )
        forces_aligned = force_interp(data_10hz['timestamp'])
        
        return {
            'obs': data_10hz['obs'],
            'action': data_10hz['action'],
            'force_10hz': self.rb['data']['robot_tcp_force'][start_idx:end_idx],
            'force_120hz': forces_aligned,
            'timestamp': data_10hz['timestamp']
        }

# 使用示例
dataset = ForceDataset(
    './demo_data/replay_buffer.zarr',
    './tcp_force_logs/tcp_force_data.json'
)

# 获取Episode 0
ep0 = dataset.get_episode(0)
print(f"obs shape: {ep0['obs'].shape}")
print(f"force_10hz shape: {ep0['force_10hz'].shape}")
print(f"force_120hz shape: {ep0['force_120hz'].shape}")
```

### 高级用法：滑动窗口
```python
class ForceWindowDataset:
    def __init__(self, zarr_path, force_json_path, window_size=16):
        self.rb = zarr.open(zarr_path, 'r')
        self.window_size = window_size
        
        # 加载和组织120Hz数据
        with open(force_json_path, 'r') as f:
            force_data = json.load(f)
        
        self.force_by_ep = {}
        for sample in force_data:
            ep_id = sample['episode_id']
            if ep_id >= 0:
                self.force_by_ep.setdefault(ep_id, []).append(sample)
    
    def __getitem__(self, idx):
        # 找到idx对应的Episode和位置
        episode_id = self._get_episode_id(idx)
        episode_idx = self._get_episode_idx(idx)
        
        # 获取观测窗口
        obs_window = self._get_obs_window(episode_id, episode_idx)
        
        # 获取对应时间的高频力数据
        force_window = self._get_force_window(episode_id, episode_idx)
        
        return {
            'obs': obs_window,
            'force': force_window
        }
```

---

## 💡 最佳实践

### 1. 数据采集
- ✅ 每次录制前用`info`检查数据完整性
- ✅ 定期归档数据（避免文件过大）
- ✅ 记录每个Episode的具体任务内容

### 2. 数据管理
```bash
# 每周工作流
# 1. 查看本周数据
python manage_tcp_force.py info

# 2. 归档本周数据
python manage_tcp_force.py archive --archive-dir ./archive/week1

# 3. 清空当前数据（开始新一周）
python manage_tcp_force.py clear
```

### 3. 数据对齐
- ✅ 使用`align_force_data.py`验证对齐效果
- ✅ 检查时间戳范围是否一致
- ✅ 可视化对比10Hz和120Hz数据

---

## 🔍 故障排查

### 问题1：Episode数量不匹配
```bash
python manage_tcp_force.py compare --zarr ./demo_data/replay_buffer.zarr
```
检查两个数据源是否同步

### 问题2：时间戳异常
- 确保系统时间正确
- 检查两个进程是否同时运行
- 查看时间戳差异

### 问题3：数据文件损坏
```bash
# 检查JSON格式
python -c "import json; json.load(open('./tcp_force_logs/tcp_force_data.json'))"

# 恢复备份
ls ./tcp_force_logs/tcp_force_data_backup_*.json
```

---

## 📚 完整文档列表

1. **TCP_FORCE_QUICK_START.md** ⭐ - 快速开始指南（推荐从这里开始）
2. **TCP_FORCE_STORAGE_GUIDE.md** - 详细存储说明和对齐方法
3. **TCP_FORCE_UPDATE_SUMMARY.md** - 更新说明和系统概览
4. **FORCE_CURRENT_USAGE.md** - 力传感器和电流功能总览
5. **README_TCP_FORCE.md** (本文档) - 完整系统说明

---

## 🎯 总结

**核心优势**：
- ✅ 10Hz和120Hz数据采用相同组织方式
- ✅ Episode管理完全对应
- ✅ 方便对齐和训练
- ✅ 丰富的管理工具
- ✅ 完整的文档和示例

**立即开始**：
```bash
# 1. 采集数据
python my_real_robot_force.py -o ./demo_data -ri 192.168.3.4 --tcp_force_log_dir ./tcp_force_logs

# 2. 查看数据
python manage_tcp_force.py info

# 3. 可视化
python manage_tcp_force.py visualize

# 4. 对齐数据
python align_force_data.py --zarr ./demo_data/replay_buffer.zarr --force-json ./tcp_force_logs/tcp_force_data.json --episode 0
```

---

**最后更新**: 2025-10-16  
**版本**: 2.0（与replay_buffer格式一致）
