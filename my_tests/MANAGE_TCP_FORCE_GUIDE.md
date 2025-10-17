# TCP力数据管理工具使用指南

## 🚀 快速开始

### 安装依赖
```bash
pip install numpy matplotlib
```

### 基本命令

#### 1. 查看数据信息
```bash
python manage_tcp_force.py info
```

输出示例：
```
======================================================================
📊 TCP力数据信息
======================================================================
文件路径: ./tcp_force_logs/tcp_force_data.json
总样本数: 5,420
文件大小: 0.85 MB

⏱️  时间信息:
  开始时间: 2025-10-16 14:35:22.456
  结束时间: 2025-10-16 14:42:33.789
  总时长: 431.33 秒 (7.19 分钟)
  平均采样间隔: 8.33 ms
  实际采样频率: 120.0 Hz

🔄 检测到 3 个运行session:
  Session 1: 1,200 样本, 10.00秒, 开始于 2025-10-16 14:35:22
  Session 2: 2,400 样本, 20.00秒, 开始于 2025-10-16 14:38:45
  Session 3: 1,820 样本, 15.17秒, 开始于 2025-10-16 14:42:18

💪 力数据统计:
  力 (Fx, Fy, Fz):
    范围: [-5.32, 8.45] N
    平均: [0.12, -0.34, 2.56] N
    标准差: [1.23, 0.98, 1.45] N
  力矩 (Mx, My, Mz):
    范围: [-0.15, 0.23] Nm
    平均: [0.01, -0.02, 0.03] Nm
    标准差: [0.04, 0.03, 0.05] Nm
======================================================================
```

#### 2. 可视化数据
```bash
# 默认输出到 ./tcp_force_logs/tcp_force_visualization.png
python manage_tcp_force.py visualize

# 指定输出路径
python manage_tcp_force.py visualize -o ./my_visualization.png
```

#### 3. 归档数据
```bash
# 归档到默认目录 ./tcp_force_logs/archive/
python manage_tcp_force.py archive

# 指定归档目录
python manage_tcp_force.py archive --archive-dir ./my_archive/
```

输出示例：
```
✅ 数据已归档到: ./tcp_force_logs/archive/tcp_force_data_archive_20251016_153045.json
   原文件保持不变
   归档样本数: 5,420
   归档文件大小: 0.85 MB
```

#### 4. 清空数据
```bash
# 清空数据（自动备份）
python manage_tcp_force.py clear

# 清空数据（不备份）
python manage_tcp_force.py clear --no-backup
```

输出示例：
```
✅ 已备份到: ./tcp_force_logs/tcp_force_data_backup_20251016_153123.json
✅ 数据已清空: ./tcp_force_logs/tcp_force_data.json
```

#### 5. 提取特定Session
```bash
# 提取Session 1
python manage_tcp_force.py extract --session 1

# 指定输出路径
python manage_tcp_force.py extract --session 2 -o ./session2_data.json
```

输出示例：
```
✅ Session 2 已提取到: ./tcp_force_logs/tcp_force_session_2.json
   样本数: 2,400
   时长: 20.00 秒
```

---

## 📋 完整命令参考

### 命令格式
```bash
python manage_tcp_force.py <command> [options]
```

### 可用命令

| 命令 | 说明 | 示例 |
|------|------|------|
| `info` | 显示数据信息 | `python manage_tcp_force.py info` |
| `visualize` | 可视化数据 | `python manage_tcp_force.py visualize` |
| `archive` | 归档数据 | `python manage_tcp_force.py archive` |
| `clear` | 清空数据 | `python manage_tcp_force.py clear` |
| `extract` | 提取特定session | `python manage_tcp_force.py extract --session 1` |

### 通用选项

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `--file, -f` | 数据文件路径 | `./tcp_force_logs/tcp_force_data.json` |
| `--output, -o` | 输出文件路径 | （根据命令而定） |
| `--archive-dir` | 归档目录 | `./tcp_force_logs/archive/` |
| `--no-backup` | 清空时不备份 | False |
| `--session` | Session索引（用于extract） | None |

---

## 💡 使用场景

### 场景1：每天查看数据增长
```bash
# 每天运行一次
python manage_tcp_force.py info
```

### 场景2：每周归档一次
```bash
# 周五晚上运行
python manage_tcp_force.py archive
# 归档后可选择清空当前数据
python manage_tcp_force.py clear
```

### 场景3：分析特定时间段
```bash
# 1. 查看有多少个session
python manage_tcp_force.py info

# 2. 提取感兴趣的session
python manage_tcp_force.py extract --session 2 -o ./analysis/session2.json

# 3. 分析提取的数据
python -c "
import json
with open('./analysis/session2.json', 'r') as f:
    data = json.load(f)
import numpy as np
forces = np.array([d['tcp_force'] for d in data])
print(f'最大力: {forces[:,:3].max():.2f} N')
"
```

### 场景4：对比不同运行的数据
```bash
# 提取所有session
for i in {1..3}; do
    python manage_tcp_force.py extract --session $i -o ./sessions/session_$i.json
done

# 然后用自定义脚本分析
```

---

## 🔧 Python API 使用

你也可以在Python脚本中直接使用这些功能：

```python
from manage_tcp_force import load_tcp_force_data, show_info, visualize

# 加载数据
data = load_tcp_force_data('./tcp_force_logs/tcp_force_data.json')

# 显示信息
show_info('./tcp_force_logs/tcp_force_data.json')

# 可视化
visualize('./tcp_force_logs/tcp_force_data.json', output_path='./my_plot.png')

# 自定义分析
import numpy as np
timestamps = np.array([entry['timestamp'] for entry in data])
forces = np.array([entry['tcp_force'] for entry in data])

# 计算力的范数
force_norms = np.linalg.norm(forces[:, :3], axis=1)
print(f"平均力大小: {force_norms.mean():.2f} N")
```

---

## 📊 数据结构

### JSON格式
```json
[
  {
    "timestamp": 1697456123.456789,  // Unix时间戳（秒）
    "tcp_force": [                    // 六维力/力矩
      0.5,   // Fx (N)
      -1.2,  // Fy (N)
      3.4,   // Fz (N)
      0.01,  // Mx (Nm)
      -0.02, // My (Nm)
      0.03   // Mz (Nm)
    ]
  },
  // ... 更多样本
]
```

---

## ⚠️ 注意事项

1. **大文件处理**
   - 文件超过100MB时，`info`和`visualize`命令可能较慢
   - 建议定期归档和清空

2. **内存使用**
   - 可视化会将所有数据加载到内存
   - 超大文件建议先提取session

3. **备份策略**
   - `clear`命令默认会备份
   - 归档不会删除原文件
   - 建议定期转移备份文件

4. **时间戳**
   - 时间戳是Unix时间（秒）
   - 包含毫秒精度

---

## 🎯 最佳实践

1. **定期查看**：每次数据收集后运行`info`命令
2. **及时可视化**：发现异常时立即可视化检查
3. **定期归档**：每周或每月归档一次
4. **适时清空**：归档后可以清空，重新开始收集
5. **Session管理**：使用`extract`命令提取特定运行的数据

---

## 📚 相关文档

- `TCP_FORCE_CUMULATIVE_USAGE.md` - 详细的使用说明
- `FORCE_CURRENT_USAGE.md` - 力传感器和电流数据总览
- `README.md` - 项目主文档

---

**Created**: 2025-10-16  
**Version**: 1.0  
**Author**: GitHub Copilot
