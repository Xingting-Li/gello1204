# 触觉传感器数据记录和可视化使用指南

## 概述

新增功能可以记录3秒的触觉传感器数据（diff图和力），并提供完整的可视化工具。

## 文件说明

### 1. `test_tactile_background_thread.py` (已更新)
- 新增 **Test 5: 数据记录保存**
- 记录3秒的触觉传感器数据
- 保存为 `.npz` 格式（NumPy压缩数组）

### 2. `visualize_tactile_recording.py` (新增)
- 读取并可视化保存的数据
- 生成多种图表用于数据分析

---

## 使用步骤

### 步骤1: 运行测试并记录数据

```bash
cd /home/xingting-ssrgroup/xingting/diffusion_policy
python test_tactile_background_thread.py
```

**测试内容**（共6个测试）:
1. ✓ 线程启动/停止
2. ✓ 缓冲区累积
3. ✓ 时间戳查询
4. ✓ 线程安全性
5. ✓ **数据记录保存** ⭐ (新增)
6. ✓ 查询性能

**数据保存位置**:
```
tactile_data_recording/
├── sensor_0_3s_data.npz        # 传感器0的数据
├── sensor_1_3s_data.npz        # 传感器1的数据
└── recording_summary.txt       # 记录摘要
```

---

### 步骤2: 可视化数据

```bash
python visualize_tactile_recording.py
```

**生成的可视化文件**:
```
tactile_data_recording/visualizations/
├── sensor_0_diff_sequence.png      # diff图像序列（5个关键时间点）
├── sensor_0_diff_statistics.png    # diff统计信息（均值、标准差等）
├── sensor_0_force_trajectory.png   # 力轨迹图（3D力向量时间序列）
├── sensor_1_diff_sequence.png
├── sensor_1_diff_statistics.png
└── sensor_1_force_trajectory.png
```

---

## 数据格式说明

### NPZ文件内容

每个 `sensor_X_3s_data.npz` 包含3个数组：

1. **`diff`**: 形状 `(N, 16, 16)`
   - N 个时间步的 16x16 差分图像
   - 表示触觉传感器的压力分布变化
   - 数值范围通常在 [-100, 100]

2. **`force`**: 形状 `(N, 3)`
   - N 个时间步的 3D 力向量 `[Fx, Fy, Fz]`
   - 单位: 牛顿 (N)
   - 从diff图像计算得到的合力

3. **`timestamps`**: 形状 `(N,)`
   - N 个时间步的时间戳
   - Unix时间戳（秒）

### 读取数据示例

```python
import numpy as np

# 读取数据
data = np.load('tactile_data_recording/sensor_0_3s_data.npz')

diff_images = data['diff']      # (N, 16, 16)
forces = data['force']           # (N, 3)
timestamps = data['timestamps']  # (N,)

# 获取第一帧数据
first_diff = diff_images[0]      # (16, 16)
first_force = forces[0]          # (3,)
first_time = timestamps[0]       # float

print(f"样本数: {len(timestamps)}")
print(f"时间跨度: {timestamps[-1] - timestamps[0]:.2f}秒")
print(f"第一帧力: Fx={first_force[0]:.3f}, Fy={first_force[1]:.3f}, Fz={first_force[2]:.3f}")
```

---

## 可视化图表说明

### 1. Diff Sequence (diff_sequence.png)
显示5个关键时间点的diff图像：
- t=0s (开始)
- t=0.75s (1/4)
- t=1.5s (中间)
- t=2.25s (3/4)
- t=3s (结束)

**用途**: 观察触觉传感器压力分布随时间的变化

### 2. Diff Statistics (diff_statistics.png)
包含4个子图：
- **Mean ± Std**: diff平均值和标准差随时间变化
- **Min/Max Range**: diff最小值和最大值范围
- **Average Diff Image**: 3秒内的平均diff图像
- **Std Dev Diff Image**: 3秒内的标准差图像

**用途**: 统计分析传感器数据的稳定性和变化幅度

### 3. Force Trajectory (force_trajectory.png)
包含4个子图：
- **Force Components**: Fx, Fy, Fz 三个分量的时间序列
- **Total Force Magnitude**: 合力大小随时间变化
- **Force Distribution**: 力分量的直方图分布
- **XY Plane Trajectory**: 力在XY平面的轨迹投影

**用途**: 分析力的方向、大小和变化趋势

---

## 测试输出示例

### Test 5: 数据记录保存

```
============================================================
Test 5: 数据记录和保存 (3秒)
============================================================
收集数据 3 秒...
收集到 87 个样本
  sensor_0: 保存 87 个样本到 tactile_data_recording/sensor_0_3s_data.npz
    - diff shape: (87, 16, 16)
    - force shape: (87, 3)
    - 时间跨度: 2.90s
    - 平均采样率: 30.0 Hz
  sensor_1: 保存 87 个样本到 tactile_data_recording/sensor_1_3s_data.npz
    - diff shape: (87, 16, 16)
    - force shape: (87, 3)
    - 时间跨度: 2.90s
    - 平均采样率: 30.0 Hz

✓ 汇总信息已保存到 tactile_data_recording/recording_summary.txt
✓ PASSED: 数据已成功保存到目录 tactile_data_recording/
```

### 数据摘要示例

```
============================================================
sensor_0 数据摘要
============================================================
样本数: 87
时间跨度: 2.90s
平均采样率: 30.0 Hz

Diff 数据:
  形状: (87, 16, 16)
  范围: [-45.23, 78.91]
  平均: 2.34
  标准差: 15.67

Force 数据:
  形状: (87, 3)
  Fx范围: [-0.123, 0.234] N
  Fy范围: [-0.089, 0.156] N
  Fz范围: [0.012, 0.567] N
  平均合力: 0.234 N
```

---

## 预期结果

### 正常情况：
- ✅ 每个传感器收集约 87-90 个样本（3秒 × 30Hz）
- ✅ 采样率接近 30 Hz
- ✅ diff图像显示有意义的压力分布
- ✅ 力数据在合理范围内（通常 < 1N）

### 异常情况：
- ❌ 样本数 < 50：采样率过低，可能传感器通信有问题
- ❌ diff全为0：传感器未正确初始化
- ❌ 力数据全为0：可能需要传感器校准

---

## 高级用法

### 自定义记录时长

修改 `test_tactile_background_thread.py` 中的 `test_data_recording()` 函数：

```python
# 将3秒改为5秒
print("收集数据 5 秒...")
time.sleep(5)  # 从 3 改为 5
```

### 自定义采样率

修改 `test_tactile_background_thread.py` 中的 `_tactile_monitor_loop()` 函数：

```python
# 从30Hz改为60Hz
time.sleep(1/60)  # 从 1/30 改为 1/60
```

### 实时预览（可选）

在可视化脚本中添加实时显示：

```python
# 在 visualize_tactile_recording.py 中
plt.show()  # 在 plt.savefig() 之后添加
```

---

## 故障排除

### 问题1: 没有生成数据文件

**检查**:
```bash
ls -la tactile_data_recording/
```

**可能原因**:
- 传感器未连接
- xensesdk 未安装
- 测试在 Test 5 之前失败

**解决**:
- 检查传感器连接
- 查看测试输出找到错误信息

### 问题2: 可视化脚本报错

**错误**: `FileNotFoundError: tactile_data_recording`

**解决**:
```bash
# 先运行测试生成数据
python test_tactile_background_thread.py
# 再运行可视化
python visualize_tactile_recording.py
```

### 问题3: 图表显示异常

**可能原因**:
- 数据范围异常
- matplotlib版本不兼容

**解决**:
```bash
pip install matplotlib --upgrade
```

---

## 总结

这套工具提供了完整的触觉传感器数据采集、存储和可视化流程：

1. **采集**: 后台线程以30Hz采集数据
2. **存储**: NPZ格式保存，方便后续分析
3. **可视化**: 多维度图表帮助理解数据

**适用场景**:
- ✓ 传感器性能测试
- ✓ 数据质量检查
- ✓ 算法开发和调试
- ✓ 触觉反馈分析
