# ✅ TCP力数据系统测试清单

## 📋 测试前准备

- [ ] 确认UR7E机器人IP：192.168.3.4
- [ ] 确认AG95夹爪连接：/dev/ttyUSB0
- [ ] 确认触觉传感器连接正常
- [ ] 创建测试目录：`mkdir -p test_data tcp_force_logs`

---

## 🧪 测试1：基础数据采集

### 步骤
```bash
python my_real_robot_force.py \
    -o ./test_data \
    -ri 192.168.3.4 \
    --tcp_force_log_dir ./tcp_force_logs
```

### 操作
1. [ ] 程序启动无错误
2. [ ] 相机画面正常显示
3. [ ] 按`C`键开始录制Episode 0
4. [ ] 移动机器人5秒
5. [ ] 按`S`键停止录制
6. [ ] 按`C`键开始录制Episode 1
7. [ ] 移动机器人5秒
8. [ ] 按`S`键停止录制
9. [ ] 按`Q`键退出

### 验证
```bash
# 检查文件存在
ls -lh test_data/replay_buffer.zarr/
ls -lh tcp_force_logs/tcp_force_data.json

# 查看120Hz数据
python manage_tcp_force.py info --file ./tcp_force_logs/tcp_force_data.json
```

### 预期结果
- [ ] `replay_buffer.zarr`存在且包含数据
- [ ] `tcp_force_data.json`存在且包含数据
- [ ] Episode数量为2（Episode 0和Episode 1）
- [ ] 每个Episode约600样本（5秒×120Hz）
- [ ] 所有样本都有episode_id字段

---

## 🧪 测试2：累积存储

### 步骤
```bash
# 第二次运行
python my_real_robot_force.py \
    -o ./test_data \
    -ri 192.168.3.4 \
    --tcp_force_log_dir ./tcp_force_logs
```

### 操作
1. [ ] 程序启动时加载已有数据（查看终端输出）
2. [ ] 按`C`键开始录制Episode 2
3. [ ] 移动机器人5秒
4. [ ] 按`S`键停止录制
5. [ ] 按`Q`键退出

### 验证
```bash
python manage_tcp_force.py info --file ./tcp_force_logs/tcp_force_data.json
```

### 预期结果
- [ ] 终端显示"Loaded XXX existing TCP force samples"
- [ ] Episode数量为3（0, 1, 2）
- [ ] 总样本数约1800（3个Episode×600样本）
- [ ] 所有Episode的episode_id正确

---

## 🧪 测试3：数据可视化

### 步骤
```bash
# 可视化所有Episode
python manage_tcp_force.py visualize --file ./tcp_force_logs/tcp_force_data.json

# 可视化特定Episode
python manage_tcp_force.py visualize --file ./tcp_force_logs/tcp_force_data.json --episode 0
```

### 预期结果
- [ ] 生成`tcp_force_visualization.png`
- [ ] 图中显示3个Episode（用红线分隔）
- [ ] 力和力矩曲线清晰可见
- [ ] 特定Episode可视化只显示该Episode

---

## 🧪 测试4：Episode提取

### 步骤
```bash
python manage_tcp_force.py extract \
    --file ./tcp_force_logs/tcp_force_data.json \
    --episode 1 \
    --output ./episode_1.json
```

### 验证
```bash
# 检查文件
ls -lh episode_1.json

# 验证内容
python -c "
import json
with open('episode_1.json', 'r') as f:
    data = json.load(f)
print(f'Samples: {len(data)}')
print(f'First sample: {data[0]}')
print(f'All episode_id == 1: {all(s[\"episode_id\"] == 1 for s in data)}')
"
```

### 预期结果
- [ ] `episode_1.json`存在
- [ ] 包含约600个样本
- [ ] 所有样本的episode_id都是1
- [ ] 每个样本包含timestamp, tcp_force, episode_id

---

## 🧪 测试5：数据对齐

### 步骤
```bash
python align_force_data.py \
    --zarr ./test_data/replay_buffer.zarr \
    --force-json ./tcp_force_logs/tcp_force_data.json \
    --episode 0 \
    --output ./aligned_ep0.npz
```

### 验证
```bash
# 检查生成的文件
ls -lh aligned_ep0.npz aligned_ep0.png

# 检查数据内容
python -c "
import numpy as np
data = np.load('aligned_ep0.npz')
print('Keys:', list(data.keys()))
print('timestamp shape:', data['timestamp'].shape)
print('force_10hz shape:', data['robot_tcp_force_10hz'].shape)
print('force_120hz shape:', data['robot_tcp_force_120hz'].shape)
print('Shapes match:', data['robot_tcp_force_10hz'].shape == data['robot_tcp_force_120hz'].shape)
"
```

### 预期结果
- [ ] 生成`aligned_ep0.npz`和`aligned_ep0.png`
- [ ] npz包含对齐后的10Hz和120Hz数据
- [ ] shape匹配（10Hz和120Hz对齐后shape相同）
- [ ] png显示10Hz和120Hz数据对比

---

## 🧪 测试6：与replay_buffer对比

### 步骤
```bash
python manage_tcp_force.py compare \
    --file ./tcp_force_logs/tcp_force_data.json \
    --zarr ./test_data/replay_buffer.zarr
```

### 预期结果
- [ ] 显示两个数据源的Episode数量
- [ ] Episode数量一致（都是3）
- [ ] 显示每个Episode的样本数对比
- [ ] 120Hz样本数约为10Hz的12倍

---

## 🧪 测试7：数据归档和清空

### 步骤
```bash
# 归档
python manage_tcp_force.py archive --file ./tcp_force_logs/tcp_force_data.json

# 检查归档
ls -lh tcp_force_logs/archive/

# 清空（带备份）
python manage_tcp_force.py clear --file ./tcp_force_logs/tcp_force_data.json

# 检查备份
ls -lh tcp_force_logs/tcp_force_data_backup_*.json
```

### 预期结果
- [ ] 归档文件创建在`tcp_force_logs/archive/`
- [ ] 原文件保持不变
- [ ] 清空前自动创建备份
- [ ] 清空后`tcp_force_data.json`为空数组`[]`

---

## 🧪 测试8：Python API使用

### 步骤
```python
# test_api.py
import json
import zarr
import numpy as np

# 加载数据
with open('./tcp_force_logs/tcp_force_data.json', 'r') as f:
    force_data = json.load(f)

rb = zarr.open('./test_data/replay_buffer.zarr', 'r')

# 按Episode组织
force_by_ep = {}
for sample in force_data:
    ep_id = sample['episode_id']
    if ep_id >= 0:
        force_by_ep.setdefault(ep_id, []).append(sample)

print(f"Total samples: {len(force_data)}")
print(f"Episodes in JSON: {sorted(force_by_ep.keys())}")
print(f"Episodes in zarr: {len(rb.attrs['episode_ends'])}")

# 检查Episode 0
ep0_samples = force_by_ep[0]
print(f"\nEpisode 0:")
print(f"  Samples: {len(ep0_samples)}")
print(f"  Time range: {ep0_samples[0]['timestamp']:.2f} ~ {ep0_samples[-1]['timestamp']:.2f}")
print(f"  Duration: {ep0_samples[-1]['timestamp'] - ep0_samples[0]['timestamp']:.2f}s")
```

### 运行
```bash
python test_api.py
```

### 预期结果
- [ ] 成功加载数据
- [ ] Episode数量一致
- [ ] 每个Episode的统计信息正确

---

## 🧪 测试9：兼容性测试（旧格式转换）

### 步骤
```python
# 创建旧格式数据
import json

old_format = {
    "0": [{"timestamp": 1.0, "tcp_force": [0,0,0,0,0,0]}],
    "1": [{"timestamp": 2.0, "tcp_force": [1,1,1,1,1,1]}]
}

with open('./tcp_force_logs/old_format.json', 'w') as f:
    json.dump(old_format, f)
```

### 验证
```bash
# 启动程序，应该自动转换
python my_real_robot_force.py -o ./test_data -ri 192.168.3.4 --tcp_force_log_dir ./tcp_force_logs
# 立即按Q退出

# 检查是否转换成功
python manage_tcp_force.py info --file ./tcp_force_logs/tcp_force_data.json
```

### 预期结果
- [ ] 程序启动时显示"Converted XXX samples from old format"
- [ ] 数据转换为新格式（列表）
- [ ] 每个样本添加了episode_id字段

---

## 📊 完整性检查清单

### 文件结构
```bash
test_data/
├── replay_buffer.zarr/
│   ├── data/
│   │   ├── timestamp
│   │   ├── robot_tcp_force  # 10Hz
│   │   └── ...
│   └── meta/
└── videos/

tcp_force_logs/
├── tcp_force_data.json       # 120Hz，主数据文件
├── archive/
│   └── tcp_force_data_archive_YYYYMMDD_HHMMSS.json
└── tcp_force_data_backup_YYYYMMDD_HHMMSS.json
```

### 数据一致性
- [ ] Episode数量一致（replay_buffer和tcp_force_data）
- [ ] Episode ID连续（0, 1, 2, ...）
- [ ] 时间戳合理（单调递增）
- [ ] 采样率正确（约120Hz）
- [ ] 力数据范围合理

---

## 🎯 测试总结

完成以上所有测试后：
- [ ] 所有基础功能正常
- [ ] 累积存储工作正常
- [ ] 数据对齐正确
- [ ] 管理工具功能完整
- [ ] 兼容性良好

**如果所有测试通过，系统可以投入使用！** ✅

---

## 🔧 问题排查

如果测试失败，请检查：

1. **连接问题**
   - UR7E机器人IP是否正确
   - 夹爪串口是否连接
   - 触觉传感器是否初始化

2. **数据问题**
   - 检查JSON格式是否正确
   - 查看错误日志
   - 验证时间戳

3. **性能问题**
   - 检查CPU使用率
   - 查看文件大小
   - 确认磁盘空间

---

**测试完成日期**: __________  
**测试人员**: __________  
**系统版本**: 2.0
