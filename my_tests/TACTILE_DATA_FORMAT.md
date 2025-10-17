## 触觉视频数据处理流程

### 数据流向

```
Xense触觉传感器
    ↓
selectSensorInfo(OutputType.Difference)
    ↓
diff图像: np.ndarray (H=700, W=400, C=3) dtype=float32
数值范围: 0-255 (已经是RGB值，无需归一化)
    ↓
cv2.VideoWriter (mp4v编码)
    ↓
tactile_0.mp4 / tactile_1.mp4
```

### 关键代码

```python
# 读取触觉diff图 (my_real_env_force.py 第150行)
_, res_force, _, _, diff, _ = sensor.selectSensorInfo(
    Sensor.OutputType.Difference  # 返回差分图像
)
diff_img = np.array(diff, dtype=np.float32)  # (700, 400, 3)
# 注意: 虽然是float32，但值域已经是[0, 255]

# 写入视频 (my_real_env_force.py 第295行)
if diff_img.dtype == np.float32:
    diff_img = diff_img.astype(np.uint8)  # 直接转换，不缩放
# RGB → BGR (OpenCV要求)
if len(diff_img.shape) == 3 and diff_img.shape[2] == 3:
    diff_img = cv2.cvtColor(diff_img, cv2.COLOR_RGB2BGR)
video_writer.write(diff_img)
```

### 常见错误

❌ **错误做法**: 归一化到[0,1]再乘255
```python
# 这会丢失原始精度！
diff_img = np.clip(diff_img, 0, 1) * 255  # ❌ 错误
```

✅ **正确做法**: 直接类型转换
```python
# 保留原始RGB值
diff_img = diff_img.astype(np.uint8)  # ✅ 正确
```

### 数据验证

录制后检查视频:
```bash
# 播放触觉视频
ffplay demo_data_test/videos/0/tactile_0.mp4

# 提取第1帧检查
ffmpeg -i demo_data_test/videos/0/tactile_0.mp4 -vframes 1 frame.png
# 检查frame.png的像素值范围应该是0-255的自然分布
```

### 存储格式

| 数据类型 | 存储位置 | 格式 | 说明 |
|---------|---------|------|------|
| 触觉diff图 | `videos/{ep}/tactile_{0,1}.mp4` | MP4视频 | 700×400×3, 30FPS, BGR |
| 触觉力数据 | `replay_buffer.zarr/data/tactile_force_{0,1}` | Zarr数组 | (N, 6) float32 |

### 性能指标

- **分辨率**: 700×400像素
- **帧率**: 30 FPS
- **编码**: MPEG-4 (mp4v)
- **文件大小**: ~5-10MB/episode
- **原zarr大小**: ~730MB/episode (节省98%+)

### 训练时读取

```python
import cv2

# 读取触觉视频帧
cap = cv2.VideoCapture('videos/0/tactile_0.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
ret, frame_bgr = cap.read()

# BGR → RGB (训练时需要)
frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

# 转回float32 (如果模型需要)
tactile_diff = frame_rgb.astype(np.float32)  # 保持0-255范围
# 或归一化: tactile_diff = frame_rgb.astype(np.float32) / 255.0
```

---
**最后更新**: 2025-10-16
**状态**: ✅ 已验证
