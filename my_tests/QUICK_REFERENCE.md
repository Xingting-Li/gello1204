# 触觉传感器数据记录 - 快速参考

## 🚀 快速开始

```bash
# 1. 运行测试并记录数据 (3秒)
python test_tactile_background_thread.py

# 2. 查看数据
python view_tactile_data.py
```

## 📂 生成的文件结构

```
tactile_data_recording/
├── sensor_0/
│   ├── diff_images/          ← 📸 90张PNG图像 (16×16灰度)
│   ├── force_data.json       ← 📊 力数据 (JSON格式)
│   └── data_backup.npz       ← 💾 原始数据备份
├── sensor_1/
│   └── (同上)
└── recording_summary.txt
```

## 📖 读取数据

### PNG图像
```python
from PIL import Image
img = Image.open('tactile_data_recording/sensor_0/diff_images/frame_0000.png')
img.show()
```

### JSON力数据
```python
import json
with open('tactile_data_recording/sensor_0/force_data.json') as f:
    data = json.load(f)
    forces = data['force_vectors']  # [[Fx, Fy, Fz], ...]
    stats = data['statistics']      # 统计信息
```

## 🔍 查看工具

```bash
python view_tactile_data.py              # 总览
python view_tactile_data.py all          # 所有详细信息
python view_tactile_data.py force sensor_0   # 力数据
python view_tactile_data.py diff sensor_1    # 图像信息
```

## 📊 数据格式

- **PNG**: 16×16灰度图，值域 0-255 (映射自 diff 的 -100~100)
- **JSON**: 力向量 [Fx, Fy, Fz]，时间戳，统计信息
- **NPZ**: 原始NumPy数组备份

## 💡 常用操作

### 创建GIF动画
```bash
python -c "
from PIL import Image
import glob
imgs = [Image.open(f) for f in sorted(glob.glob('tactile_data_recording/sensor_0/diff_images/*.png'))]
imgs[0].save('animation.gif', save_all=True, append_images=imgs[1:], duration=33)
"
```

### 绘制力曲线
```python
import json, numpy as np, matplotlib.pyplot as plt
with open('tactile_data_recording/sensor_0/force_data.json') as f:
    d = json.load(f)
forces = np.array(d['force_vectors'])
times = np.array(d['relative_time'])
plt.plot(times, forces)
plt.show()
```

## 📏 文件大小

3秒记录 (~90帧):
- PNG图像: ~27 KB
- JSON力数据: ~15 KB
- NPZ备份: ~25 KB
- **总计: ~67 KB** (每个传感器)

## ✅ 优点

- ✅ PNG - 通用格式，直接查看
- ✅ JSON - 人类可读，易于解析
- ✅ 小文件 - 高效压缩
- ✅ 有备份 - .npz保留精确数据

## 📚 详细文档

查看 `TACTILE_PNG_JSON_FORMAT.md` 了解完整说明
