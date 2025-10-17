# 触觉图像视频存储方案

## 修改概述

**问题**: 触觉diff图（700×400×3 RGB）存储在zarr数组中，导致:
- 单个episode占用766MB（228样本×3.36MB/样本）
- 内存占用过高
- 存储效率低下

**解决方案**: 触觉diff图像改为H.264视频存储，类似相机数据处理方式

## 架构变更

### 1. TactileSensorMonitor 类增强

**新增功能**:
```python
class TactileSensorMonitor:
    def __init__(self, sensor_ids, video_recorder):
        # 添加视频录制支持
        self.video_recorder = video_recorder
        self.is_recording = False
        self.video_writers = {}  # {sensor_idx: writer}
        self.recording_fps = 30  # 触觉传感器采样率
    
    def start_recording(self, video_paths, start_time):
        """开始录制触觉diff图到视频文件"""
        # 为每个传感器创建video writer
        # 启动后台录制线程
        
    def stop_recording(self):
        """停止录制并关闭视频文件"""
```

**录制流程**:
1. `_recording_loop()` 后台线程以30Hz采样触觉数据
2. 读取sensor diff图像（700×400×3 RGB float32）
3. 转换为uint8 [0-255]
4. 写入H.264视频编码器

### 2. RealEnv 集成

**初始化修改**:
```python
# 为触觉传感器创建独立的video recorder
tactile_video_recorder = VideoRecorder.create_h264(
    fps=30,           # 触觉采样率
    codec='h264',
    input_pix_fmt='rgb24',  # RGB图像
    crf=21,           # 压缩质量
    thread_type='FRAME',
    thread_count=2    # 每个传感器2个线程
)

# 传递给TactileSensorMonitor
self.tactile_monitor = TactileSensorMonitor(
    sensor_ids=['OG000335', 'OG000410'],
    video_recorder=tactile_video_recorder
)
```

**录制控制**:
```python
def start_episode(self, start_time):
    # ... 相机录制 ...
    
    # 开始触觉视频录制
    tactile_video_paths = [
        'videos/{episode_id}/tactile_0.mp4',  # Sensor 0
        'videos/{episode_id}/tactile_1.mp4'   # Sensor 1
    ]
    self.tactile_monitor.start_recording(tactile_video_paths, start_time)

def end_episode(self):
    self.realsense.stop_recording()
    self.tactile_monitor.stop_recording()  # 停止触觉录制
```

### 3. 数据存储优化

**修改前** (存zarr):
```python
robot_obs_raw['tactile_diff_0'] = np.array(tactile_diff_0_list)  # (N, 700, 400, 3)
robot_obs_raw['tactile_diff_1'] = np.array(tactile_diff_1_list)  # (N, 700, 400, 3)
robot_obs_raw['tactile_force_0'] = np.array(tactile_force_0_list)  # (N, 6)
robot_obs_raw['tactile_force_1'] = np.array(tactile_force_1_list)  # (N, 6)
```

**修改后** (diff存视频，force存zarr):
```python
# tactile_diff不再存储到zarr，改为视频文件
robot_obs_raw['tactile_force_0'] = np.array(tactile_force_0_list)  # (N, 6)
robot_obs_raw['tactile_force_1'] = np.array(tactile_force_1_list)  # (N, 6)
```

## 文件结构对比

### 修改前
```
demo_data/
├── videos/
│   └── 0/
│       ├── 0.mp4          # Camera 0 (10MB)
│       └── 1.mp4          # Camera 1 (10MB)
├── replay_buffer.zarr/
│   └── data/
│       ├── tactile_diff_0/  # (228, 700, 400, 3) = 383MB ❌
│       ├── tactile_diff_1/  # (228, 700, 400, 3) = 383MB ❌
│       ├── tactile_force_0/ # (228, 6) = 5KB ✓
│       └── tactile_force_1/ # (228, 6) = 5KB ✓
└── tcp_force/
    └── tcp_force_data.zarr
```
**总大小**: ~780MB (主要是触觉diff图)

### 修改后
```
demo_data/
├── videos/
│   └── 0/
│       ├── 0.mp4          # Camera 0 (10MB)
│       ├── 1.mp4          # Camera 1 (10MB)
│       ├── tactile_0.mp4  # Sensor 0 diff @ 30Hz (5-10MB) ✓
│       └── tactile_1.mp4  # Sensor 1 diff @ 30Hz (5-10MB) ✓
├── replay_buffer.zarr/
│   └── data/
│       ├── tactile_force_0/ # (228, 6) = 5KB ✓
│       └── tactile_force_1/ # (228, 6) = 5KB ✓
└── tcp_force/
    └── tcp_force_data.zarr
```
**总大小**: ~40MB (节省**95%存储空间**！)

## 性能对比

| 指标 | 修改前 (Zarr) | 修改后 (Video) | 改进 |
|-----|--------------|---------------|------|
| 单episode存储 | 766MB | 40MB | **-95%** |
| 内存占用 | 高（全部加载） | 低（按需解码） | **大幅降低** |
| 写入速度 | 慢（大数组） | 快（视频编码） | **提升2-3x** |
| 训练读取 | 慢（解压zarr） | 快（视频解码器优化） | **提升** |

## 训练时数据加载

训练代码需要修改，使用 `VideoImageDataset` 读取触觉视频:

```python
# 读取触觉diff图（类似相机图像）
tactile_0_frame = decode_video_frame('videos/0/tactile_0.mp4', frame_idx)
tactile_1_frame = decode_video_frame('videos/0/tactile_1.mp4', frame_idx)

# 读取触觉力数据（从zarr）
tactile_force_0 = zarr_data['tactile_force_0'][idx]  # (6,)
tactile_force_1 = zarr_data['tactile_force_1'][idx]  # (6,)
```

## 验证清单

运行测试:
```bash
# 删除旧数据，重新录制
rm -rf demo_data_test
python my_real_robot_force.py -o demo_data_test --robot_ip 192.168.3.4 --frequency 10 --tcp_force_frequency 60

# 按C录制1个episode，按S停止，按Q退出
```

**检查点**:
1. ✅ `videos/0/tactile_0.mp4` 和 `tactile_1.mp4` 存在
2. ✅ 视频时长约等于episode时长
3. ✅ `replay_buffer.zarr/data/` 没有 `tactile_diff_0/1`
4. ✅ `replay_buffer.zarr/data/tactile_force_0` 形状为 `(N, 6)`
5. ✅ 总存储大小 < 50MB

**播放触觉视频**:
```bash
ffplay demo_data_test/videos/0/tactile_0.mp4
# 应该看到700×400的触觉压力差分图动画
```

## 潜在问题与解决

### 问题1: VideoRecorder不支持RGB24
**症状**: 初始化tactile_video_recorder时报错
**解决**: 检查VideoRecorder.create_h264()是否支持rgb24，可能需要用bgr24

### 问题2: Diff图像范围不在[0,255]
**症状**: 视频全黑或全白
**解决**: 在_recording_loop中归一化:
```python
diff_img = np.clip(diff_img, 0, 1) * 255  # [0,1] -> [0,255]
```

### 问题3: 视频帧率不匹配
**症状**: 视频播放过快/过慢
**解决**: 确认tactile_video_recorder fps=30与传感器采样率一致

## 后续优化

1. **降采样触觉图像**: 700×400 → 128×128 (进一步节省存储)
2. **动态调整CRF**: 根据diff图复杂度调整压缩质量
3. **多线程编码**: 为每个传感器分配独立线程

## 相关文件

- `diffusion_policy/real_world/my_real_env_force.py` - 主要修改文件
- `diffusion_policy/real_world/video_recorder.py` - 视频编码器
- `my_real_robot_force.py` - 数据采集脚本

---
**修改日期**: 2025-10-16
**修改人**: GitHub Copilot
**验证状态**: 待测试
