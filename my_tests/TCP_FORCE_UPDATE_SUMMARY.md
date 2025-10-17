# 🎉 TCP力数据存储方式更新总结

## ✅ 已完成的修改

### 1. **数据存储方式改进**
**之前**：按Episode分开存储（字典格式）
```json
{
  "0": [{...}, {...}],
  "1": [{...}, {...}]
}
```

**现在**：连续存储+episode_id字段（与replay_buffer一致）
```json
[
  {"timestamp": ..., "tcp_force": [...], "episode_id": 0},
  {"timestamp": ..., "tcp_force": [...], "episode_id": 0},
  {"timestamp": ..., "tcp_force": [...], "episode_id": 1},
  ...
]
```

### 2. **修改的文件**

#### `rtde_interpolation_controller_force.py`
- ✅ 数据结构从字典改为列表
- ✅ 每个样本添加`episode_id`字段
- ✅ 兼容旧格式（自动转换）
- ✅ 传递episode_id通过命令队列

#### `my_real_env_force.py`
- ✅ 在`exec_joint_actions`中传递episode_id给robot controller

#### `manage_tcp_force.py` (全新)
- ✅ 支持新的连续存储格式
- ✅ `info`命令：显示Episode统计
- ✅ `visualize`命令：可视化（支持按Episode）
- ✅ `extract`命令：提取特定Episode
- ✅ `compare`命令：与replay_buffer.zarr对比
- ✅ `archive`/`clear`命令：数据管理

#### 新增文件
- ✅ `align_force_data.py` - 数据对齐示例脚本
- ✅ `TCP_FORCE_STORAGE_GUIDE.md` - 详细存储说明
- ✅ `TCP_FORCE_QUICK_START.md` - 快速使用指南

---

## 🎯 数据格式对比

### replay_buffer.zarr (10Hz)
```
特点：连续数组 + episode_ends标记边界
结构：
├── data/
│   ├── timestamp [0, 0.1, 0.2, ..., 10.0, 10.1, ...]
│   ├── robot_tcp_force [..., ..., ..., ..., ...]
│   └── ...
└── meta/
    └── episode_ends [100, 250, 380]  ← Episode边界
```

### tcp_force_data.json (120Hz)
```
特点：连续列表 + episode_id字段
结构：
[
  {timestamp: 0.000, tcp_force: [...], episode_id: 0},
  {timestamp: 0.008, tcp_force: [...], episode_id: 0},
  ...
  {timestamp: 10.000, tcp_force: [...], episode_id: 1},
  ...
]
```

**相同点**：
- ✅ 都是连续存储
- ✅ 都可以按Episode分组
- ✅ 都支持时间戳对齐
- ✅ 都支持累积追加

---

## 📋 使用流程

### 1. 数据采集
```bash
python my_real_robot_force.py \
    -o ./demo_data \
    -ri 192.168.3.4 \
    --tcp_force_log_dir ./tcp_force_logs

# 操作：
# C - 开始录制Episode 0
# S - 停止
# C - 开始录制Episode 1  
# S - 停止
# Q - 退出
```

**生成文件**：
- `./demo_data/replay_buffer.zarr` (10Hz，包含视觉+机器人状态)
- `./tcp_force_logs/tcp_force_data.json` (120Hz TCP力)

### 2. 查看数据
```bash
python manage_tcp_force.py info

# 输出：
# Episode数量: 2
# Episode 0: 4,200 样本, 35.00秒
# Episode 1: 6,000 样本, 50.00秒
# 总样本数: 10,200
```

### 3. 可视化
```bash
# 可视化所有Episode
python manage_tcp_force.py visualize

# 可视化特定Episode
python manage_tcp_force.py visualize --episode 0
```

### 4. 数据对齐
```bash
python align_force_data.py \
    --zarr ./demo_data/replay_buffer.zarr \
    --force-json ./tcp_force_logs/tcp_force_data.json \
    --episode 0 \
    --output ./aligned_ep0.npz
```

### 5. 训练时使用
```python
import json
import zarr
from scipy.interpolate import interp1d

# 加载数据
replay_buffer = zarr.open('./demo_data/replay_buffer.zarr', 'r')
with open('./tcp_force_logs/tcp_force_data.json', 'r') as f:
    force_data = json.load(f)

# 按Episode分组
force_by_ep = {}
for s in force_data:
    ep_id = s['episode_id']
    if ep_id >= 0:  # 过滤未录制数据
        force_by_ep.setdefault(ep_id, []).append(s)

# 对齐Episode 0
episode_ends = replay_buffer.attrs['episode_ends']
timestamps_10hz = replay_buffer['data']['timestamp'][0:episode_ends[0]]

force_120hz = force_by_ep[0]
timestamps_120hz = np.array([s['timestamp'] for s in force_120hz])
forces_120hz = np.array([s['tcp_force'] for s in force_120hz])

# 插值到10Hz
interp = interp1d(timestamps_120hz, forces_120hz, axis=0, kind='linear')
forces_aligned = interp(timestamps_10hz)

# 现在forces_aligned与10Hz数据对齐
```

---

## 🛠️ 管理工具

```bash
# 查看信息
python manage_tcp_force.py info

# 可视化
python manage_tcp_force.py visualize [--episode N]

# 提取Episode
python manage_tcp_force.py extract --episode 1 -o ep1.json

# 与zarr对比
python manage_tcp_force.py compare --zarr ./demo_data/replay_buffer.zarr

# 归档数据
python manage_tcp_force.py archive

# 清空数据
python manage_tcp_force.py clear
```

---

## ✨ 优势

1. **与replay_buffer一致**
   - 相同的组织逻辑（连续存储）
   - 相同的Episode概念
   - 方便对齐和训练

2. **灵活性**
   - 支持任意采样率
   - 支持时间戳对齐
   - 支持按Episode处理

3. **可扩展性**
   - 易于添加新字段
   - 易于处理不同Episode
   - 易于与其他数据源融合

4. **向后兼容**
   - 自动转换旧格式
   - 不影响现有工作流

---

## 📚 文档

- `TCP_FORCE_QUICK_START.md` - **快速上手**（推荐从这里开始）
- `TCP_FORCE_STORAGE_GUIDE.md` - 详细存储说明和对齐方法
- `FORCE_CURRENT_USAGE.md` - 力传感器和电流总览
- `manage_tcp_force.py --help` - 工具使用帮助
- `align_force_data.py --help` - 对齐工具帮助

---

## 🎓 示例代码

完整示例请查看：
- `align_force_data.py` - 数据对齐和可视化
- `manage_tcp_force.py` - 数据管理工具

---

**更新时间**: 2025-10-16  
**版本**: 2.0（与replay_buffer格式一致）
