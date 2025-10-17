## 触觉视频存储修复总结

### 问题
- VideoRecorder.start() 参数错误
- 需要为每个触觉传感器独立管理视频写入

### 解决方案
改用 **OpenCV VideoWriter** 而不是 VideoRecorder:

```python
# 每个传感器使用独立的cv2.VideoWriter
video_writer_0 = cv2.VideoWriter(
    path,
    cv2.VideoWriter_fourcc(*'mp4v'),  # MP4容器
    30,  # FPS
    (width, height)
)
```

### 关键修改

1. **start_recording()**: 只保存视频路径，不立即创建writer
2. **_recording_loop()**: 在录制线程中创建cv2.VideoWriter
   - 第一帧确定分辨率
   - **使用原始RGB值，不进行归一化** (触觉传感器已提供0-255范围)
   - 类型转换: float32 → uint8 (直接转换，不缩放)
   - RGB→BGR颜色空间转换 (OpenCV要求)
   - 循环写入帧 @ 30Hz
3. **stop_recording()**: 在finally块中释放writer

### 测试步骤

```bash
# 1. 删除旧数据
rm -rf demo_data_test

# 2. 运行采集
python my_real_robot_force.py -o demo_data_test --robot_ip 192.168.3.4 --frequency 10 --tcp_force_frequency 60

# 操作: C → 执行任务 → S → Q

# 3. 验证
bash verify_tactile_video.sh
```

### 预期输出

```
demo_data_test/
├── videos/0/
│   ├── 0.mp4           # Camera 0
│   ├── 1.mp4           # Camera 1
│   ├── tactile_0.mp4   # ✅ Sensor 0 diff @ 30Hz
│   └── tactile_1.mp4   # ✅ Sensor 1 diff @ 30Hz
└── replay_buffer.zarr/
    └── data/
        ├── tactile_force_0/  # ✅ (N, 6) force only
        └── tactile_force_1/  # ✅ (N, 6) force only
```

### 注意事项

1. **视频编码器**: 使用 `mp4v` (MPEG-4)，兼容性好
   - 如需H.264: 改为 `'avc1'` 或 `'h264'`
   
2. **颜色空间**: 触觉diff图是RGB，OpenCV需要BGR
   - 自动转换: `cv2.cvtColor(img, cv2.COLOR_RGB2BGR)`
   
3. **数据类型**: 触觉diff是float32，但数值已在0-255范围
   - 直接转换: `img.astype(uint8)` (不归一化，保留原始值)
   
4. **分辨率**: 700×400像素（触觉传感器原始分辨率）

### 故障排查

**问题**: 视频文件为0字节
- **原因**: VideoWriter未正确初始化
- **检查**: `video_writer.isOpened()`

**问题**: 视频播放全黑
- **原因**: 数据范围错误
- **解决**: 添加 `np.clip(img, 0, 1)`

**问题**: 录制线程崩溃
- **检查**: 终端输出的traceback
- **日志**: 应有 "Sensor 0/1 video writer initialized"

---
**状态**: ✅ 已修复
**日期**: 2025-10-16
