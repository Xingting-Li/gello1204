# 触觉传感器数据记录 - PNG + JSON 格式

## 🎯 新的数据格式

### ✅ Diff 数据 → PNG 图像
- 每一帧保存为单独的 PNG 文件
- 16x16 灰度图像
- 归一化范围: [-100, 100] → [0, 255]

### ✅ 力数据 → JSON 文件
- 力向量、时间戳、统计信息
- 易于读取和处理
- 包含完整的元数据

---

## 📂 目录结构

运行测试后会生成以下结构：

```
tactile_data_recording/
├── sensor_0/
│   ├── diff_images/              # PNG 图像序列
│   │   ├── frame_0000.png        # 第1帧 (16x16灰度)
│   │   ├── frame_0001.png        # 第2帧
│   │   ├── frame_0002.png
│   │   └── ...                   # ~90张图像 @ 30Hz × 3s
│   ├── force_data.json           # 力数据 (JSON格式)
│   └── data_backup.npz           # 原始数据备份 (NumPy)
│
├── sensor_1/
│   └── (同上结构)
│
└── recording_summary.txt         # 记录摘要
```

---

## 🚀 快速开始

### 步骤1: 运行测试并记录数据

```bash
cd /home/xingting-ssrgroup/xingting/diffusion_policy
python test_tactile_background_thread.py
```

**输出示例**:
```
============================================================
Test 5: 数据记录和保存 (3秒)
============================================================
收集数据 3 秒...
收集到 87 个样本

处理 sensor_0...
  - diff shape: (87, 16, 16)
  - force shape: (87, 3)
  - 时间跨度: 2.90s
  - 平均采样率: 30.0 Hz
  正在保存 87 张 diff 图像...
  ✓ 已保存 diff 图像到: tactile_data_recording/sensor_0/diff_images/
  ✓ 已保存力数据到: tactile_data_recording/sensor_0/force_data.json
  ✓ 已保存 npz 备份到: tactile_data_recording/sensor_0/data_backup.npz
```

---

### 步骤2: 查看数据

#### 方法1: 使用查看工具 (推荐)

```bash
# 查看数据总览
python view_tactile_data.py

# 查看所有详细信息
python view_tactile_data.py all

# 查看特定传感器的力数据
python view_tactile_data.py force sensor_0

# 查看特定传感器的图像信息
python view_tactile_data.py diff sensor_1
```

#### 方法2: 直接读取文件

**读取PNG图像**:
```python
from PIL import Image
import numpy as np

# 读取第一帧
img = Image.open('tactile_data_recording/sensor_0/diff_images/frame_0000.png')
img_array = np.array(img)  # (16, 16) 灰度图

print(f"图像大小: {img.size}")  # (16, 16)
print(f"像素范围: [{img_array.min()}, {img_array.max()}]")

# 显示图像
img.show()
```

**读取JSON力数据**:
```python
import json
import numpy as np

# 读取JSON
with open('tactile_data_recording/sensor_0/force_data.json', 'r') as f:
    data = json.load(f)

# 获取力向量
forces = np.array(data['force_vectors'])  # (N, 3)
times = np.array(data['relative_time'])   # (N,)

# 获取统计信息
stats = data['statistics']
print(f"Fx 平均: {stats['fx_mean']:.3f} N")
print(f"合力均值: {stats['magnitude_mean']:.3f} N")

# 获取元数据
meta = data['metadata']
print(f"采样率: {meta['sampling_rate_hz']:.1f} Hz")
```

---

## 📊 JSON 文件格式详解

### force_data.json 结构

```json
{
  "force_vectors": [           // 力向量数组
    [0.123, -0.045, 0.234],   // [Fx, Fy, Fz] 第1帧
    [0.125, -0.043, 0.236],   // 第2帧
    ...
  ],
  
  "timestamps": [              // 绝对时间戳
    1729012345.678,
    1729012345.711,
    ...
  ],
  
  "relative_time": [           // 相对时间 (从0开始)
    0.0,
    0.033,
    0.066,
    ...
  ],
  
  "metadata": {
    "sensor_id": "sensor_0",
    "num_samples": 87,
    "duration_seconds": 2.90,
    "sampling_rate_hz": 30.0,
    "start_time": 1729012345.678,
    "end_time": 1729012348.578
  },
  
  "statistics": {
    "fx_mean": 0.123,
    "fx_std": 0.045,
    "fx_min": -0.234,
    "fx_max": 0.456,
    "fy_mean": -0.034,
    "fy_std": 0.028,
    "fy_min": -0.156,
    "fy_max": 0.078,
    "fz_mean": 0.234,
    "fz_std": 0.067,
    "fz_min": 0.012,
    "fz_max": 0.567,
    "magnitude_mean": 0.245,
    "magnitude_max": 0.589
  }
}
```

---

## 🖼️ PNG 图像详解

### 图像属性
- **尺寸**: 16 × 16 像素
- **模式**: 灰度 ('L')
- **数据类型**: uint8 (0-255)
- **命名**: `frame_0000.png`, `frame_0001.png`, ...

### 像素值映射
```
原始 diff 值: [-100, 100]
    ↓ 归一化
PNG 像素值: [0, 255]

公式: pixel_value = (diff_value + 100) / 200 * 255
```

### 还原原始值
```python
import numpy as np
from PIL import Image

# 读取PNG
img = Image.open('frame_0000.png')
pixel_values = np.array(img)  # 0-255

# 还原原始diff值
diff_values = (pixel_values / 255.0) * 200 - 100  # -100到100
```

---

## 📈 数据分析示例

### 示例1: 绘制力曲线

```python
import json
import numpy as np
import matplotlib.pyplot as plt

# 读取数据
with open('tactile_data_recording/sensor_0/force_data.json', 'r') as f:
    data = json.load(f)

forces = np.array(data['force_vectors'])
times = np.array(data['relative_time'])

# 绘制三个分量
plt.figure(figsize=(10, 6))
plt.plot(times, forces[:, 0], label='Fx', linewidth=2)
plt.plot(times, forces[:, 1], label='Fy', linewidth=2)
plt.plot(times, forces[:, 2], label='Fz', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('Force (N)')
plt.title('Force Trajectory')
plt.legend()
plt.grid(True)
plt.show()
```

### 示例2: 创建diff动画

```python
from PIL import Image
import glob

# 读取所有图像
image_files = sorted(glob.glob('tactile_data_recording/sensor_0/diff_images/*.png'))
images = [Image.open(f) for f in image_files]

# 保存为GIF动画
images[0].save(
    'diff_animation.gif',
    save_all=True,
    append_images=images[1:],
    duration=33,  # 30 FPS
    loop=0
)
print("✓ 动画已保存为 diff_animation.gif")
```

### 示例3: 统计分析

```python
import json
import numpy as np

with open('tactile_data_recording/sensor_0/force_data.json', 'r') as f:
    data = json.load(f)

forces = np.array(data['force_vectors'])

# 计算合力
magnitudes = np.linalg.norm(forces, axis=1)

# 统计
print("力统计分析:")
print(f"  平均合力: {magnitudes.mean():.3f} N")
print(f"  最大合力: {magnitudes.max():.3f} N")
print(f"  标准差: {magnitudes.std():.3f} N")
print(f"  > 0.5N 的样本: {(magnitudes > 0.5).sum()} / {len(magnitudes)}")
```

---

## 🔧 高级功能

### 自定义记录时长

修改 `test_tactile_background_thread.py`:
```python
# 在 test_data_recording() 函数中
print("收集数据 5 秒...")  # 从3改为5
time.sleep(5)  # 从3改为5
```

### 更改diff归一化范围

修改保存PNG的代码:
```python
# 使用自适应范围
diff_min = diff_frame.min()
diff_max = diff_frame.max()
diff_normalized = np.clip(
    (diff_frame - diff_min) / (diff_max - diff_min) * 255,
    0, 255
).astype(np.uint8)
```

### 批量处理

```python
import os
import glob

# 处理所有传感器的所有帧
for sensor_dir in glob.glob('tactile_data_recording/sensor_*'):
    sensor_id = os.path.basename(sensor_dir)
    print(f"处理 {sensor_id}...")
    
    # 读取JSON
    json_path = os.path.join(sensor_dir, 'force_data.json')
    with open(json_path) as f:
        force_data = json.load(f)
    
    # 读取所有PNG
    png_files = sorted(glob.glob(os.path.join(sensor_dir, 'diff_images', '*.png')))
    
    # 处理...
    print(f"  力数据: {len(force_data['force_vectors'])} 个样本")
    print(f"  图像: {len(png_files)} 张")
```

---

## 📦 文件大小参考

3秒记录 (~90帧 @ 30Hz):

| 文件 | 大小 | 说明 |
|------|------|------|
| frame_XXXX.png | ~0.3 KB | 单张图像 (16×16灰度) |
| diff_images/ | ~27 KB | 所有PNG图像 (90张) |
| force_data.json | ~15 KB | JSON格式力数据 |
| data_backup.npz | ~25 KB | NumPy压缩备份 |
| **总计** | **~67 KB** | 单个传感器全部数据 |

---

## ❓ 常见问题

### Q: 为什么保存PNG而不是直接保存NumPy数组？

**A:** PNG的优势:
- ✅ 通用格式，任何图像查看器都能打开
- ✅ 文件小 (压缩效率高)
- ✅ 易于可视化检查
- ✅ 方便制作动画/视频
- ✅ 保留了 `.npz` 备份用于精确计算

### Q: JSON文件会不会太大？

**A:** 不会，优势明显:
- ✅ 3秒数据只有 ~15 KB
- ✅ 人类可读，易于调试
- ✅ 任何语言都能轻松解析
- ✅ 包含完整的元数据和统计信息

### Q: 如何快速查看所有图像？

**A:** 多种方法:
```bash
# 方法1: 使用图像查看器
nautilus tactile_data_recording/sensor_0/diff_images/

# 方法2: 创建GIF动画
python -c "
from PIL import Image
import glob
imgs = [Image.open(f) for f in sorted(glob.glob('tactile_data_recording/sensor_0/diff_images/*.png'))]
imgs[0].save('animation.gif', save_all=True, append_images=imgs[1:], duration=33, loop=0)
"

# 方法3: 使用查看工具
python view_tactile_data.py diff sensor_0
```

### Q: 可以转换回NumPy格式吗？

**A:** 可以，已经保存了备份:
```python
import numpy as np

# 直接加载备份
data = np.load('tactile_data_recording/sensor_0/data_backup.npz')
diff_array = data['diff']    # (N, 16, 16)
force_array = data['force']  # (N, 3)
```

---

## 🎉 总结

### 新格式的优势

| 特性 | PNG + JSON | 纯NumPy |
|------|-----------|----------|
| 可视化 | ✅ 直接打开查看 | ❌ 需要代码 |
| 文件大小 | ✅ 更小 (~40KB) | ⚠️ 较大 (~50KB) |
| 跨平台 | ✅ 通用格式 | ⚠️ 需要Python |
| 易读性 | ✅ 图像+文本 | ❌ 二进制 |
| 精度 | ⚠️ 8-bit | ✅ float64 |
| 备份 | ✅ 仍保留.npz | ✅ 原生格式 |

**最佳实践**: 
- 用 PNG + JSON 快速查看和分享
- 用 `.npz` 备份进行精确计算和分析

---

## 📚 相关文件

- `test_tactile_background_thread.py` - 测试和记录脚本
- `view_tactile_data.py` - 数据查看工具
- `visualize_tactile_recording.py` - 高级可视化 (可选)
