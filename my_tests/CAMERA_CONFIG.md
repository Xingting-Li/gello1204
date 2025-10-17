# RealSense D435 相机配置

## 📷 当前配置

### 已连接的D435相机
- **相机1 (camera_0)**: `134722070414`
- **相机2 (camera_1)**: `215222077435`

## 🔧 配置位置

### 1. my_real_robot_force.py (带GUI版本)
```python
RealEnv(
    ...
    camera_serial_numbers=['134722070414', '215222077435'],
    ...
)
```

### 2. my_real_robot_force_headless.py (无GUI版本)
```python
RealEnv(
    ...
    camera_serial_numbers=['134722070414', '215222077435'],
    ...
)
```

## 📊 相机数据格式

### 观测数据中的键名
- `camera_0`: 第一个相机 (134722070414)
- `camera_1`: 第二个相机 (215222077435)

### 数据形状
- 分辨率: `(640, 480, 3)` - RGB格式
- 帧率: 30 FPS
- 存储频率: 10Hz (与控制频率同步)

## 🎥 可视化模式

### 多相机网格显示 (my_real_robot_force.py)
```python
enable_multi_cam_vis=True,  # 启用多相机网格显示
multi_camera_vis=True,       # 命令行参数
```
- 自动计算最优网格布局 (2相机 → 1行2列)
- 实时显示所有相机视图

### 单相机显示
```python
enable_multi_cam_vis=False,
vis_camera_idx=0,  # 选择显示哪个相机 (0或1)
```

## 🔍 如何检测当前连接的相机

### 方法1: Python命令
```bash
python -c "from diffusion_policy.real_world.multi_realsense import SingleRealsense; print(SingleRealsense.get_connected_devices_serial())"
```

### 方法2: Intel RealSense Viewer
```bash
realsense-viewer
```

### 方法3: 系统命令
```bash
rs-enumerate-devices | grep "Serial Number"
```

## 📝 修改相机配置

### 添加新相机
1. 检测序列号:
```python
from diffusion_policy.real_world.multi_realsense import SingleRealsense
serials = SingleRealsense.get_connected_devices_serial()
print(serials)
```

2. 更新配置:
```python
camera_serial_numbers=['134722070414', '215222077435', 'NEW_SERIAL_HERE']
```

### 更改相机顺序
修改列表中的序列号顺序即可改变 `camera_0`, `camera_1` 的对应关系：
```python
# 交换相机0和相机1
camera_serial_numbers=['215222077435', '134722070414']
```

### 使用单个相机
```python
camera_serial_numbers=['134722070414']  # 只使用第一个相机
```

## ⚙️ 相机参数设置

### 曝光和增益
```python
env.realsense.set_exposure(exposure=120, gain=0)
```
- `exposure`: 曝光时间 (μs)，范围: 1-10000
- `gain`: 增益，范围: 0-128

### 白平衡
```python
env.realsense.set_white_balance(white_balance=5900)
```
- 单位: 色温 (Kelvin)
- 范围: 2800-6500

### 自动调节
```python
# 启用自动曝光
env.realsense.set_exposure(exposure=-1)  # -1表示自动

# 启用自动白平衡
env.realsense.set_white_balance(white_balance=-1)  # -1表示自动
```

## 📦 数据存储

### Replay Buffer结构
```
replay_buffer.zarr/
├── data/
│   ├── camera_0/       # 相机1的RGB图像 (N, H, W, 3)
│   ├── camera_1/       # 相机2的RGB图像 (N, H, W, 3)
│   ├── robot_eef_pose/
│   ├── robot_joint/
│   └── ...
└── meta/
    └── episode_ends
```

### 视频录制
```
output_dir/
└── videos/
    ├── 0/              # Episode 0
    │   ├── 0.mp4       # 相机0视频
    │   └── 1.mp4       # 相机1视频
    ├── 1/              # Episode 1
    │   ├── 0.mp4
    │   └── 1.mp4
    └── ...
```

## 🚀 快速测试

### 测试相机连接
```bash
python -c "
from diffusion_policy.real_world.multi_realsense import SingleRealsense
import numpy as np

serials = SingleRealsense.get_connected_devices_serial()
print('检测到 {} 个相机'.format(len(serials)))
for i, s in enumerate(serials):
    print('  相机{}: {}'.format(i, s))
"
```

### 测试数据采集
```bash
bash run_with_tcp_force.sh
```

### 检查采集的数据
```bash
python check_zarr_data.py <output>/replay_buffer.zarr
```

应该看到类似输出：
```
Data keys: ['camera_0', 'camera_1', 'robot_eef_pose', ...]
  camera_0: shape=(50, 640, 480, 3), dtype=uint8
  camera_1: shape=(50, 640, 480, 3), dtype=uint8
```

## ⚠️ 注意事项

1. **USB带宽限制**
   - 2个D435相机需要USB 3.0接口
   - 建议使用不同的USB控制器
   - 如果带宽不足，可能需要降低分辨率或帧率

2. **相机初始化顺序**
   - 系统按序列号列表顺序初始化
   - 确保触觉传感器在相机之后初始化（避免USB冲突）

3. **序列号固定**
   - 相机序列号是硬件固定的，不会改变
   - 即使重新插拔，序列号保持不变

4. **多相机同步**
   - 当前配置下，相机异步采集
   - 时间戳对齐通过软件插值实现
   - 如需硬件同步，需要额外配置（外部触发）

## 🛠️ 故障排查

### 问题1: 检测不到相机
```bash
# 检查USB连接
lsusb | grep Intel

# 重启udev规则
sudo udevadm control --reload-rules
sudo udevadm trigger
```

### 问题2: 相机初始化失败
```python
# 检查相机是否被其他进程占用
ps aux | grep realsense
pkill -9 -f realsense
```

### 问题3: 图像质量问题
```python
# 调整曝光
env.realsense.set_exposure(exposure=200, gain=16)

# 调整白平衡
env.realsense.set_white_balance(white_balance=4000)
```

## 📅 更新记录

- 2025-10-16: 配置双D435相机 (134722070414, 215222077435)
- 初始配置: 自动检测所有连接的相机
