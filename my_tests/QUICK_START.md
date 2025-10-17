# 🎯 快速启动指南 - 修复版

## ✅ 所有问题已修复！

### 修复的问题
1. ✅ **图像维度错误**: 添加灰度图像检测和转换
2. ✅ **f-string语法**: 改用.format()以保证兼容性
3. ✅ **Qt平台插件**: 使用xcb代替offscreen
4. ✅ **重复import**: 移除重复的os导入

## 🚀 立即开始使用

### 方法1: 快速启动脚本
```bash
bash run_interactive_demo.sh
```

### 方法2: 直接运行
```bash
python my_real_robot_force.py \
    -o demo_data \
    --robot_ip 192.168.3.4 \
    --frequency 10 \
    --tcp_force_frequency 120
```

## ⌨️ 操作说明

程序启动后（看到"Ready!"提示），使用以下按键：

| 按键 | 功能 | 详情 |
|------|------|------|
| **C** | 开始录制 | 启动episode，保存所有传感器数据 |
| **S** | 停止录制 | 结束episode，数据自动保存到zarr |
| **Q** | 退出程序 | 安全关闭所有设备 |
| **Backspace** | 删除episode | 删除最近一个episode（需确认） |
| **Space** | Stage标记 | 切换任务阶段标记 |

## 📊 系统状态确认

启动后应该看到：
```
TCP force logging enabled: demo_data/tcp_force @ 120Hz
[RealEnv] Starting realsense...
[RealEnv] Starting robot...
[RTDEController] TCP force logging thread started
[TCPForceLogger] Started high-frequency force logging at 120Hz
[RealEnv] Realsense ready!
[RealEnv] Robot ready!
[RealEnv] Starting gripper monitor...
[RealEnv] Initializing tactile sensors...
✓ Tactile sensors initialized
[RealEnv] All components ready!
Ready!  <-- 看到这个就可以开始使用了
```

## 🎮 数据收集工作流

```
1. 运行程序
   bash run_interactive_demo.sh

2. 等待"Ready!"提示

3. 按 C 键
   → 屏幕显示"Recording!"
   → 开始记录所有传感器数据

4. 执行任务
   → 机器人跟随SmallArm移动
   → 实时显示双相机视图

5. 按 S 键
   → 自动保存episode
   → 显示"Stopped."

6. 重复步骤3-5收集更多数据

7. 按 Q 键退出
```

## 📦 输出数据

每次按C→S完成一个episode后，数据保存在：
```
demo_data/
├── replay_buffer.zarr       # 主要观测数据 10Hz
│   ├── camera_0 (N, 640, 480, 3)
│   ├── camera_1 (N, 640, 480, 3)
│   ├── robot_joint (N, 6)
│   ├── robot_gripper (N,)
│   ├── robot_tcp_force (N, 6)
│   ├── tactile_diff_0 (N, 700, 400, 3)
│   ├── tactile_diff_1 (N, 700, 400, 3)
│   └── action (N, 7)
├── tcp_force/
│   └── tcp_force_data.zarr  # 高频力数据 120Hz
│       ├── tcp_force (M, 6)  # M ≈ N × 12
│       └── timestamp (M,)
└── videos/
    └── 0/
        ├── 0.mp4            # 相机0录像
        └── 1.mp4            # 相机1录像
```

## 🔍 数据检查

### 检查观测数据
```bash
python check_zarr_data.py demo_data/replay_buffer.zarr
```

### 检查120Hz力数据
```bash
python check_tcp_force_data.py demo_data/tcp_force/tcp_force_data.zarr
```

## ⚡ 性能指标

- **控制频率**: 10Hz
- **相机采集**: 30Hz (双D435)
- **TCP力记录**: 120Hz (独立线程)
- **触觉传感器**: 30Hz (双传感器)
- **夹爪监控**: 100Hz (后台线程)
- **机器人控制**: 125Hz (RTDE)

## 🛠️ 自定义配置

### 修改TCP力频率
```bash
python my_real_robot_force.py \
    -o demo_data \
    --robot_ip 192.168.3.4 \
    --tcp_force_frequency 200  # 改为200Hz
```

### 修改控制频率
```bash
python my_real_robot_force.py \
    -o demo_data \
    --robot_ip 192.168.3.4 \
    --frequency 20  # 改为20Hz
```

### 单相机模式
```bash
python my_real_robot_force.py \
    -o demo_data \
    --robot_ip 192.168.3.4 \
    --multi_camera_vis False \
    --vis_camera_idx 0
```

## ⚠️ 故障排查

### 问题1: GUI无法显示
```bash
# 设置DISPLAY环境变量
export DISPLAY=:0
python my_real_robot_force.py ...
```

### 问题2: 相机初始化失败
```bash
# 检测相机
python -c "from diffusion_policy.real_world.multi_realsense import SingleRealsense; print(SingleRealsense.get_connected_devices_serial())"

# 杀死占用进程
pkill -9 -f realsense
```

### 问题3: 触觉传感器失败
- 程序会自动处理失败，继续运行
- 触觉数据将为None，不影响其他传感器

### 问题4: 机器人连接失败
```bash
# 测试连接
ping 192.168.3.4

# 检查RTDE端口
nc -zv 192.168.3.4 30004
```

## 📝 代码修改记录

### 2025-10-16 最新修复
- ✅ 修复图像维度错误（2D灰度图转3D RGB）
- ✅ 移除所有f-string，改用.format()
- ✅ Qt平台插件改为xcb
- ✅ 移除重复的import语句
- ✅ 添加图像通道数检测

### 核心修改
```python
# 图像维度修复
if len(resized_frame.shape) == 2:
    resized_frame = cv2.cvtColor(resized_frame, cv2.COLOR_GRAY2BGR)
elif resized_frame.shape[2] == 3:
    resized_frame = resized_frame[:, :, ::-1]
```

## 🎓 使用技巧

1. **首次运行**: 建议使用 `-j` 参数初始化关节位置
2. **安全第一**: 确保机器人周围无障碍物
3. **多episode**: 建议收集20-50个episodes作为演示数据
4. **Stage标记**: 使用Space键标记任务的不同阶段
5. **视觉检查**: 实时监控双相机视图确保数据质量

## 📚 相关文档

- 详细使用指南: `INTERACTIVE_DEMO_GUIDE.md`
- 相机配置: `CAMERA_CONFIG.md`
- TCP力配置: `TCP_FORCE_FREQUENCY_CONFIG.md`

## 🎉 开始收集数据！

```bash
bash run_interactive_demo.sh
# 等待 "Ready!"
# 按 C 开始
# 按 S 停止
# 按 Q 退出
```

祝数据收集顺利！ 🚀
