# TCP力数据使用快速指南

## 🎯 数据存储方式（与replay_buffer.zarr完全一致）

### replay_buffer.zarr（10Hz）
```
连续存储 + episode_ends标记边界
[样本0, 样本1, ..., 样本99,  | Episode 0边界
 样本100, 样本101, ..., 样本249, | Episode 1边界  
 样本250, 样本251, ..., 样本399] | Episode 2边界
```

### tcp_force_data.json（120Hz）
```json
[
  {"timestamp": 1697456123.456, "tcp_force": [...], "episode_id": 0},
  {"timestamp": 1697456123.464, "tcp_force": [...], "episode_id": 0},
  ...
  {"timestamp": 1697456143.789, "tcp_force": [...], "episode_id": 1},
  ...
]
```

**关键特点**：
- ✅ 连续存储所有样本
- ✅ 每个样本包含`episode_id`字段
- ✅ 方便按Episode分组
- ✅ 方便与10Hz数据对齐

---

## 🚀 使用流程

### 1. 数据采集
```bash
# 启动数据采集
python my_real_robot_force.py -o ./demo_data -ri 192.168.3.4 --tcp_force_log_dir ./tcp_force_logs

# 操作：
# - 按'C': 开始录制Episode 0
# - 按'S': 停止录制
# - 按'C': 开始录制Episode 1
# - 按'S': 停止录制
# - 按'Q': 退出

# 结果：
# ./demo_data/replay_buffer.zarr  ← 10Hz数据（视觉+机器人状态）
# ./tcp_force_logs/tcp_force_data.json  ← 120Hz TCP力数据
```

### 2. 查看数据
```bash
# 查看120Hz力数据信息
python manage_tcp_force.py info

# 输出示例：
# Episode数量: 2
# Episode 0: 4,200 样本, 35.00秒
# Episode 1: 6,000 样本, 50.00秒
```

### 3. 数据对齐
```bash
# 对齐Episode 0的10Hz和120Hz数据
python align_force_data.py \
    --zarr ./demo_data/replay_buffer.zarr \
    --force-json ./tcp_force_logs/tcp_force_data.json \
    --episode 0 \
    --output ./aligned_episode_0.npz

# 生成：
# - aligned_episode_0.npz: 对齐后的数据
# - aligned_episode_0.png: 可视化对比图
```

### 4. 训练时使用
```python
import json
import zarr
import numpy as np
from scipy.interpolate import interp1d

# 加载数据
replay_buffer = zarr.open('./demo_data/replay_buffer.zarr', 'r')
with open('./tcp_force_logs/tcp_force_data.json', 'r') as f:
    force_data = json.load(f)

# 按Episode组织120Hz数据
force_by_episode = {}
for sample in force_data:
    ep_id = sample['episode_id']
    if ep_id >= 0:
        if ep_id not in force_by_episode:
            force_by_episode[ep_id] = []
        force_by_episode[ep_id].append(sample)

# 获取Episode 0的数据
episode_ends = replay_buffer.attrs['episode_ends']
obs_10hz = replay_buffer['data']['robot_eef_pose'][0:episode_ends[0]]
timestamps_10hz = replay_buffer['data']['timestamp'][0:episode_ends[0]]

# 获取120Hz力数据并插值到10Hz
force_samples = force_by_episode[0]
timestamps_120hz = np.array([s['timestamp'] for s in force_samples])
forces_120hz = np.array([s['tcp_force'] for s in force_samples])

force_interp = interp1d(timestamps_120hz, forces_120hz, axis=0, kind='linear')
forces_aligned = force_interp(timestamps_10hz)

# 现在obs_10hz和forces_aligned的shape对应
print(f"obs shape: {obs_10hz.shape}")
print(f"force shape: {forces_aligned.shape}")
```

---

## 🛠️ 管理工具命令

### 查看信息
```bash
python manage_tcp_force.py info
```

### 可视化
```bash
# 可视化所有Episode
python manage_tcp_force.py visualize

# 可视化特定Episode
python manage_tcp_force.py visualize --episode 1
```

### 提取Episode
```bash
python manage_tcp_force.py extract --episode 1 -o episode_1.json
```

### 与replay_buffer对比
```bash
python manage_tcp_force.py compare --zarr ./demo_data/replay_buffer.zarr
```

### 归档和清空
```bash
# 归档当前数据
python manage_tcp_force.py archive

# 清空数据（自动备份）
python manage_tcp_force.py clear
```

---

## 📊 数据结构对比

| 特性 | replay_buffer.zarr (10Hz) | tcp_force_data.json (120Hz) |
|------|---------------------------|----------------------------|
| 格式 | Zarr（二进制） | JSON（文本） |
| 采样率 | 10 Hz | 120 Hz |
| 组织方式 | 连续数组 + episode_ends | 连续列表 + episode_id |
| 包含数据 | 视觉、机器人状态、动作、TCP力 | TCP力（高频） |
| Episode标记 | episode_ends数组 | 每个样本的episode_id字段 |
| 访问方式 | zarr切片 | JSON过滤 |

---

## 💡 最佳实践

### 1. 数据采集
- ✅ 每次录制前检查磁盘空间
- ✅ 使用`info`命令确认数据正确存储
- ✅ 定期归档数据

### 2. 数据对齐
- ✅ 使用时间戳进行插值对齐
- ✅ 检查Episode ID一致性
- ✅ 验证对齐后的数据shape

### 3. 训练使用
- ✅ 过滤掉episode_id=-1的数据（未录制状态）
- ✅ 使用插值对齐到训练需要的采样率
- ✅ 考虑使用滑动窗口处理高频数据

---

## 🔍 故障排查

### 问题1：Episode数量不匹配
```bash
# 检查两个数据源的Episode数量
python manage_tcp_force.py compare --zarr ./demo_data/replay_buffer.zarr
```

### 问题2：时间戳不对齐
- 确保两个程序同时运行
- 检查系统时间是否同步

### 问题3：数据文件过大
```bash
# 归档旧数据
python manage_tcp_force.py archive

# 清空当前数据
python manage_tcp_force.py clear
```

---

## 📚 相关文档

- `TCP_FORCE_STORAGE_GUIDE.md` - 详细存储说明
- `FORCE_CURRENT_USAGE.md` - 力传感器和电流总览
- `README.md` - 项目主文档

---

## 🎓 完整示例

```bash
# 1. 采集数据
python my_real_robot_force.py -o ./demo_data -ri 192.168.3.4 --tcp_force_log_dir ./tcp_force_logs

# 2. 查看数据
python manage_tcp_force.py info

# 3. 可视化
python manage_tcp_force.py visualize --episode 0

# 4. 对齐数据
python align_force_data.py \
    --zarr ./demo_data/replay_buffer.zarr \
    --force-json ./tcp_force_logs/tcp_force_data.json \
    --episode 0 \
    --output ./aligned_ep0.npz

# 5. 训练（使用对齐后的数据）
# ... 你的训练代码 ...
```

---

**Created**: 2025-10-16  
**Version**: 2.0  
**Author**: GitHub Copilot
