# TCP力高频数据累积存储说明

## 🎯 功能概述

修改后，120Hz的TCP力数据会累积保存到**同一个文件**中，就像`replay_buffer.zarr`一样。

---

## 📊 新的存储方式

### 文件结构

```
./tcp_force_logs/
└── tcp_force_data.json    # ⭐ 固定文件名，所有数据累积在此
```

### 数据格式

```json
[
  {
    "timestamp": 1697456123.456789,
    "tcp_force": [0.5, -1.2, 3.4, 0.01, -0.02, 0.03]
  },
  {
    "timestamp": 1697456123.465123,
    "tcp_force": [0.6, -1.1, 3.5, 0.01, -0.02, 0.03]
  },
  // ... 第一次运行的所有数据 ...
  {
    "timestamp": 1697456223.123456,
    "tcp_force": [0.4, -1.0, 3.2, 0.02, -0.01, 0.04]
  },
  // ... 第二次运行的数据追加在后面 ...
  {
    "timestamp": 1697456323.789012,
    "tcp_force": [0.7, -1.3, 3.6, 0.01, -0.03, 0.02]
  }
  // ... 更多运行的数据继续追加 ...
]
```

---

## 🔄 工作流程

### 第一次运行

```bash
python my_real_robot_force.py \
    -o ./demo_data \
    -ri 192.168.3.4 \
    --tcp_force_log_dir ./tcp_force_logs
```

**发生的事情**：
1. 检查 `./tcp_force_logs/tcp_force_data.json` 是否存在
2. 文件不存在，创建空数组 `[]`
3. 程序运行，记录1000个样本（假设运行8秒，120Hz）
4. 程序退出，保存到文件

**文件内容**：
```json
[
  {"timestamp": 1697456123.456, "tcp_force": [...]},
  {"timestamp": 1697456123.464, "tcp_force": [...]},
  // ... 共1000个样本
]
```

### 第二次运行（程序重启）

```bash
# 再次运行相同命令
python my_real_robot_force.py \
    -o ./demo_data \
    -ri 192.168.3.4 \
    --tcp_force_log_dir ./tcp_force_logs
```

**发生的事情**：
1. 检查 `./tcp_force_logs/tcp_force_data.json` 是否存在
2. ✅ 文件存在，**加载现有的1000个样本**
3. 打印：`Loaded 1000 existing TCP force samples`
4. 程序运行，继续记录800个新样本（假设运行6.7秒）
5. 程序退出，保存**全部1800个样本**到文件

**文件内容**：
```json
[
  // 第一次运行的1000个样本
  {"timestamp": 1697456123.456, "tcp_force": [...]},
  // ...
  {"timestamp": 1697456131.456, "tcp_force": [...]},
  
  // 第二次运行追加的800个样本
  {"timestamp": 1697456223.123, "tcp_force": [...]},
  // ...
  {"timestamp": 1697456229.823, "tcp_force": [...]}
]
```

### 第三次运行

```bash
# 继续运行
python my_real_robot_force.py \
    -o ./demo_data \
    -ri 192.168.3.4 \
    --tcp_force_log_dir ./tcp_force_logs
```

**发生的事情**：
1. 加载现有的1800个样本
2. 打印：`Loaded 1800 existing TCP force samples`
3. 记录新数据，追加到1800个样本后面
4. 保存全部数据

---

## 📈 数据增长示意

```
第一次运行:
[1000 samples]
Total: 1000

第二次运行:
[1000 samples from run 1] + [800 samples from run 2]
Total: 1800

第三次运行:
[1000 + 800] + [1200 samples from run 3]
Total: 3000

第N次运行:
[累积的所有样本] + [新样本]
Total: 不断增长
```

---

## 🔍 数据查询和分析

### 1. 查看总数据量

```python
import json

with open('./tcp_force_logs/tcp_force_data.json', 'r') as f:
    data = json.load(f)

print(f"总样本数: {len(data)}")
print(f"第一个样本时间: {data[0]['timestamp']}")
print(f"最后一个样本时间: {data[-1]['timestamp']}")

# 计算总时长
total_duration = data[-1]['timestamp'] - data[0]['timestamp']
print(f"总记录时长: {total_duration:.2f} 秒")
```

### 2. 按时间段查询

```python
import json
import numpy as np
from datetime import datetime

with open('./tcp_force_logs/tcp_force_data.json', 'r') as f:
    data = json.load(f)

# 查询特定时间段的数据（例如：1697456200 到 1697456300）
start_time = 1697456200
end_time = 1697456300

filtered_data = [
    entry for entry in data 
    if start_time <= entry['timestamp'] <= end_time
]

print(f"时间段内样本数: {len(filtered_data)}")

# 提取力数据
forces = np.array([entry['tcp_force'] for entry in filtered_data])
print(f"力范围: [{forces[:,:3].min():.2f}, {forces[:,:3].max():.2f}] N")
```

### 3. 识别不同运行的session

```python
import json
import numpy as np

with open('./tcp_force_logs/tcp_force_data.json', 'r') as f:
    data = json.load(f)

# 识别时间间隔大的位置（可能是程序重启）
timestamps = [entry['timestamp'] for entry in data]
time_diffs = np.diff(timestamps)

# 找出间隔大于1秒的位置（很可能是程序重启）
restart_indices = np.where(time_diffs > 1.0)[0]

print(f"检测到 {len(restart_indices) + 1} 个运行session:")
start_idx = 0
for i, restart_idx in enumerate(restart_indices):
    end_idx = restart_idx + 1
    session_samples = end_idx - start_idx
    session_duration = timestamps[restart_idx] - timestamps[start_idx]
    print(f"  Session {i+1}: {session_samples} 样本, {session_duration:.2f}秒")
    start_idx = end_idx

# 最后一个session
last_session_samples = len(data) - start_idx
last_session_duration = timestamps[-1] - timestamps[start_idx]
print(f"  Session {len(restart_indices)+1}: {last_session_samples} 样本, {last_session_duration:.2f}秒")
```

### 4. 可视化多次运行的数据

```python
import json
import numpy as np
import matplotlib.pyplot as plt

with open('./tcp_force_logs/tcp_force_data.json', 'r') as f:
    data = json.load(f)

# 提取数据
timestamps = np.array([entry['timestamp'] for entry in data])
forces = np.array([entry['tcp_force'] for entry in data])

# 转换为相对时间
time_rel = timestamps - timestamps[0]

# 识别session边界
time_diffs = np.diff(timestamps)
restart_indices = np.where(time_diffs > 1.0)[0] + 1

# 绘图
plt.figure(figsize=(15, 10))

# 力 (Fx, Fy, Fz)
plt.subplot(2, 1, 1)
plt.plot(time_rel, forces[:, 0], label='Fx', alpha=0.7)
plt.plot(time_rel, forces[:, 1], label='Fy', alpha=0.7)
plt.plot(time_rel, forces[:, 2], label='Fz', alpha=0.7)

# 标记session边界
for idx in restart_indices:
    plt.axvline(x=time_rel[idx], color='red', linestyle='--', alpha=0.5, label='Session boundary')

plt.xlabel('Time (s)')
plt.ylabel('Force (N)')
plt.legend()
plt.title('TCP Force - All Sessions')
plt.grid(True)

# 力矩 (Mx, My, Mz)
plt.subplot(2, 1, 2)
plt.plot(time_rel, forces[:, 3], label='Mx', alpha=0.7)
plt.plot(time_rel, forces[:, 4], label='My', alpha=0.7)
plt.plot(time_rel, forces[:, 5], label='Mz', alpha=0.7)

# 标记session边界
for idx in restart_indices:
    plt.axvline(x=time_rel[idx], color='red', linestyle='--', alpha=0.5)

plt.xlabel('Time (s)')
plt.ylabel('Torque (Nm)')
plt.legend()
plt.title('TCP Torque - All Sessions')
plt.grid(True)

plt.tight_layout()
plt.savefig('./tcp_force_logs/tcp_force_visualization.png', dpi=150)
plt.show()

print(f"可视化已保存到: ./tcp_force_logs/tcp_force_visualization.png")
```

---

## 🗑️ 清空数据

如果你想重新开始收集数据：

```bash
# 删除累积的数据文件
rm ./tcp_force_logs/tcp_force_data.json

# 或者重命名保存旧数据
mv ./tcp_force_logs/tcp_force_data.json \
   ./tcp_force_logs/tcp_force_data_backup_$(date +%Y%m%d_%H%M%S).json
```

---

## ⚙️ 与 replay_buffer.zarr 的对比

| 特性 | replay_buffer.zarr | tcp_force_data.json |
|------|-------------------|---------------------|
| **数据类型** | 所有观测和动作 | 仅TCP力（120Hz） |
| **累积方式** | Episode级别累积 | 时间戳连续累积 |
| **文件格式** | Zarr（压缩数组） | JSON（文本） |
| **数据分隔** | episode_ends数组 | 时间戳间隔 |
| **用于训练** | ✅ 是 | ❌ 否（仅分析） |
| **频率** | 10Hz | 120Hz |
| **按C/S控制** | ✅ 是 | ❌ 否（程序运行就记录） |

---

## 📝 注意事项

### 1. 文件大小
- 120Hz × 6个float × 8字节 ≈ 5.76 KB/秒
- 1小时 ≈ 20 MB
- 建议定期归档或清理

### 2. 内存使用
- 程序启动时会加载全部历史数据到内存
- 如果文件过大（>100MB），可能影响启动速度
- 建议每隔一段时间归档旧数据

### 3. 数据完整性
- JSON格式保证人类可读
- 但不如Zarr高效
- 不建议用于训练，仅用于分析

### 4. 时间戳连续性
- 不同session之间时间戳是连续的
- 通过时间间隔可以识别不同的运行

---

## 🎯 最佳实践

### 场景1：长期数据收集
```bash
# 每天运行，数据自动累积
python my_real_robot_force.py \
    -o ./demo_data \
    -ri 192.168.3.4 \
    --tcp_force_log_dir ./tcp_force_logs
```

### 场景2：定期归档
```bash
# 每周归档一次
DATE=$(date +%Y%m%d)
mv ./tcp_force_logs/tcp_force_data.json \
   ./tcp_force_logs/archive/tcp_force_data_week_${DATE}.json
```

### 场景3：提取特定Episode的力数据
```python
import zarr
import json
import numpy as np

# 加载replay buffer
root = zarr.open('./demo_data/replay_buffer.zarr', mode='r')
episode_ends = root['meta']['episode_ends'][:]

# 加载TCP力日志
with open('./tcp_force_logs/tcp_force_data.json', 'r') as f:
    tcp_force_log = json.load(f)

# 获取Episode 0的时间范围
episode_idx = 0
if episode_idx == 0:
    start_sample = 0
else:
    start_sample = episode_ends[episode_idx - 1]
end_sample = episode_ends[episode_idx]

# 从replay buffer获取时间戳
episode_timestamps = root['data']['timestamp'][start_sample:end_sample]
start_time = episode_timestamps[0]
end_time = episode_timestamps[-1]

# 从TCP力日志中提取对应时间段的数据
episode_tcp_force = [
    entry for entry in tcp_force_log
    if start_time <= entry['timestamp'] <= end_time
]

print(f"Episode {episode_idx}:")
print(f"  Replay buffer samples: {end_sample - start_sample}")
print(f"  High-freq TCP force samples: {len(episode_tcp_force)}")
print(f"  Time range: {start_time:.3f} to {end_time:.3f}")
```

---

## ✅ 总结

修改后的特性：

1. ✅ **累积存储**：所有运行的TCP力数据累积在同一个文件
2. ✅ **自动加载**：程序启动自动加载历史数据
3. ✅ **与zarr一致**：存储行为与`replay_buffer.zarr`相同
4. ✅ **无需手动管理**：不会产生多个文件
5. ✅ **易于分析**：所有数据在一个地方，便于处理

**现在，你可以像使用`replay_buffer.zarr`一样，多次运行程序收集TCP力数据，所有数据都会累积到一个文件中！** 🎉

---

**Created**: 2025-10-16  
**Version**: 2.0 (Cumulative)  
**Author**: GitHub Copilot
