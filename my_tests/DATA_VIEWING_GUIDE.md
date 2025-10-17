# 数据查看指南

## 📊 您采集的数据概览

根据您刚才的采集，`demo_data` 目录包含：

### Episode统计
- **Episode 0**: 146帧 (14.6秒)
- **Episode 1**: 132帧 (13.2秒)
- **总计**: 278帧数据

### 数据组成

#### 1. Replay Buffer (10Hz观测数据)
位置: `demo_data/replay_buffer.zarr/`

包含的传感器数据：
- `robot_joint` (278, 6) - 机器人关节角度
- `robot_eef_pose` (278, 6) - 末端执行器位姿 (x, y, z, rx, ry, rz)
- `robot_gripper` (278,) - 夹爪开度
- `robot_tcp_force` (278, 6) - TCP力/力矩 (10Hz采样)
- `tactile_diff_0` (278, 700, 400, 3) - 触觉传感器0差分图像
- `tactile_diff_1` (278, 700, 400, 3) - 触觉传感器1差分图像
- `tactile_force_0` (278, 6) - 触觉传感器0力向量
- `tactile_force_1` (278, 6) - 触觉传感器1力向量
- `action` (278, 7) - 动作数据 (6D pose + gripper)
- `timestamp` (278,) - 时间戳

#### 2. TCP Force高频数据 (60Hz)
位置: `demo_data/tcp_force/tcp_force_data.zarr/`

- **总样本数**: 3394
- **持续时间**: 56.9秒
- **实际频率**: 59.7Hz

力/力矩统计：
```
Fx: min=-0.99, max=0.05, mean=-0.43 N
Fy: min=3.06, max=3.98, mean=3.52 N
Fz: min=-1.51, max=-0.83, mean=-1.16 N
Mx: min=-0.09, max=-0.06, mean=-0.07 Nm
My: min=-0.06, max=-0.03, mean=-0.05 Nm
Mz: min=0.00, max=0.02, mean=0.01 Nm
```

#### 3. 视频文件
位置: `demo_data/videos/`

- `videos/0/0.mp4` - Episode 0, 相机0 (296 KB)
- `videos/0/1.mp4` - Episode 0, 相机1 (364 KB)
- `videos/1/0.mp4` - Episode 1, 相机0
- `videos/1/1.mp4` - Episode 1, 相机1

## 🔍 数据查看方法

### 方法1: 快速查看数据统计
```bash
python -c "
import zarr
root = zarr.open('demo_data/replay_buffer.zarr', 'r')
ends = root['meta']['episode_ends'][:]
print('Episodes:', len(ends))
for i, end in enumerate(ends):
    start = 0 if i == 0 else ends[i-1]
    print('Episode {}: {} frames'.format(i, end - start))
"
```

### 方法2: 查看zarr数据结构
```bash
# 查看所有数据键
ls demo_data/replay_buffer.zarr/data/

# 查看TCP force数据
ls demo_data/tcp_force/tcp_force_data.zarr/
```

### 方法3: 使用Python读取特定数据
```python
import zarr
import numpy as np

# 打开replay buffer
root = zarr.open('demo_data/replay_buffer.zarr', 'r')

# 读取Episode 0的数据
episode_ends = root['meta']['episode_ends'][:]
start = 0
end = episode_ends[0]

# 读取机器人关节角度
joint_angles = root['data']['robot_joint'][start:end]
print("Episode 0 关节角度形状:", joint_angles.shape)

# 读取触觉图像
tactile = root['data']['tactile_diff_0'][start:end]
print("Episode 0 触觉图像形状:", tactile.shape)

# 读取高频TCP force
tcp_force_root = zarr.open('demo_data/tcp_force/tcp_force_data.zarr', 'r')
force_data = tcp_force_root['tcp_force'][:]
timestamps = tcp_force_root['timestamp'][:]
print("TCP force 样本数:", len(force_data))
```

### 方法4: 播放视频
```bash
# 播放相机0的Episode 0视频
vlc demo_data/videos/0/0.mp4

# 或使用ffplay
ffplay demo_data/videos/0/0.mp4
```

### 方法5: 可视化触觉和机器人数据（需要GUI）
```bash
# 播放Episode 0（包含触觉图像和机器人状态）
python visualize_collected_data.py demo_data 0

# 播放Episode 1
python visualize_collected_data.py demo_data 1
```

## 📈 数据分析示例

### 绘制TCP力曲线
```python
import zarr
import matplotlib.pyplot as plt

# 加载TCP force数据
root = zarr.open('demo_data/tcp_force/tcp_force_data.zarr', 'r')
force = root['tcp_force'][:]
timestamp = root['timestamp'][:]

# 绘制Fx, Fy, Fz
plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
plt.plot(timestamp - timestamp[0], force[:, 0], label='Fx')
plt.plot(timestamp - timestamp[0], force[:, 1], label='Fy')
plt.plot(timestamp - timestamp[0], force[:, 2], label='Fz')
plt.xlabel('Time (s)')
plt.ylabel('Force (N)')
plt.legend()
plt.grid(True)
plt.title('TCP Force')

# 绘制Mx, My, Mz
plt.subplot(2, 1, 2)
plt.plot(timestamp - timestamp[0], force[:, 3], label='Mx')
plt.plot(timestamp - timestamp[0], force[:, 4], label='My')
plt.plot(timestamp - timestamp[0], force[:, 5], label='Mz')
plt.xlabel('Time (s)')
plt.ylabel('Torque (Nm)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('tcp_force_plot.png', dpi=150)
plt.show()
```

### 查看触觉图像
```python
import zarr
import cv2
import numpy as np

root = zarr.open('demo_data/replay_buffer.zarr', 'r')

# 读取Episode 0的第一帧触觉图像
tactile_0 = root['data']['tactile_diff_0'][0]
tactile_1 = root['data']['tactile_diff_1'][0]

# 显示
cv2.imshow('Tactile Sensor 0', tactile_0)
cv2.imshow('Tactile Sensor 1', tactile_1)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 或保存为图片
cv2.imwrite('tactile_0_frame0.png', tactile_0)
cv2.imwrite('tactile_1_frame0.png', tactile_1)
```

## 💾 数据大小

当前采集的数据占用空间（估算）：
- Replay buffer: ~1-2 GB（包含两个700×400×3的触觉图像序列）
- TCP force: ~1 MB（高频力数据很小）
- Videos: ~2-3 MB（H.264压缩视频）

**建议**: 如果只需要训练策略网络，不需要重新播放视频，可以删除 `videos/` 目录节省空间。

## 🎯 用于训练

这些数据已经可以直接用于训练diffusion policy：

```bash
python train.py --config-name=train_diffusion_unet_hybrid_workspace \
    task.dataset_path=demo_data/replay_buffer.zarr \
    task.shape_meta.obs.camera_0.shape=[3,96,96] \
    task.shape_meta.obs.tactile_diff_0.shape=[3,84,48]
```

**注意**: 您可能需要根据实际采集的传感器调整配置文件中的 `shape_meta`。

## ✅ 数据验证检查清单

- [x] Episode 0: 146帧 ✓
- [x] Episode 1: 132帧 ✓
- [x] TCP force 高频数据: 3394样本 @ 59.7Hz ✓
- [x] 触觉传感器数据: 2个传感器 × 278帧 ✓
- [x] 相机视频: 2个相机 × 2个episodes ✓
- [x] 机器人关节/末端位姿数据完整 ✓

🎉 **数据采集成功！所有传感器数据完整。**
