# 交互式数据收集使用指南

## 🚀 快速启动

### 方法1: 使用启动脚本（推荐）
```bash
bash run_interactive_demo.sh
```

### 方法2: 直接运行Python脚本
```bash
python my_real_robot_force.py \
    -o demo_data \
    --robot_ip 192.168.3.4 \
    --frequency 10 \
    --tcp_force_frequency 120
```

## ⌨️ 键盘控制

### 录制控制
| 按键 | 功能 | 说明 |
|------|------|------|
| **C** | 开始录制 | 启动episode录制，所有传感器数据开始保存 |
| **S** | 停止录制 | 结束当前episode，保存数据到zarr文件 |
| **Q** | 退出程序 | 关闭所有设备，安全退出 |
| **Backspace** | 删除episode | 删除最近一个录制的episode |
| **Space** | Stage标记 | 切换stage标记（可用于多阶段任务） |

### 使用流程
```
1. 启动程序 → 等待"Ready!"提示
2. 按 C 键 → 开始录制
3. 执行任务 → 机器人跟随SmallArm移动
4. 按 S 键 → 停止录制，自动保存
5. 重复 2-4 → 收集多个episodes
6. 按 Q 键 → 退出程序
```

## 📊 系统配置

### 传感器配置
- **相机**: 双D435 (134722070414, 215222077435) @ 30Hz
- **机器人**: UR @ 125Hz控制循环
- **TCP力**: 独立线程 @ 120Hz记录
- **触觉**: 双传感器 (OG000335, OG000410) @ 30Hz
- **夹爪**: AG95 @ 100Hz后台监控
- **观测频率**: 10Hz（所有传感器时间戳对齐）

### 数据输出
```
demo_data_YYYYMMDD_HHMMSS/
├── replay_buffer.zarr       # 主观测数据 (10Hz)
│   ├── camera_0             # 相机1 RGB图像
│   ├── camera_1             # 相机2 RGB图像
│   ├── robot_eef_pose       # 末端位姿
│   ├── robot_joint          # 关节角度
│   ├── robot_gripper        # 夹爪位置
│   ├── robot_tcp_force      # TCP力/力矩
│   ├── tactile_diff_0       # 触觉传感器1
│   ├── tactile_diff_1       # 触觉传感器2
│   └── action               # 执行的动作
├── tcp_force/
│   └── tcp_force_data.zarr  # 高频TCP力数据 (120Hz)
└── videos/
    ├── 0/
    │   ├── 0.mp4            # Episode 0, 相机0
    │   └── 1.mp4            # Episode 0, 相机1
    └── ...
```

## 🎮 SmallArm控制

### 控制方式
- **SmallArm伪数据模式**: 生成模拟关节角度
- **基准位置**: [0, -1.57, -1.57, -1.57, 1.57, 0]
- **噪声幅度**: 0.01弧度
- **慢变化**: 0.1Hz正弦波

### 机器人跟随
```python
# 机器人会跟随SmallArm生成的关节角度
# 每个控制周期(100ms):
#   1. SmallArm生成7D状态 (6关节 + 1夹爪)
#   2. RealEnv执行关节控制
#   3. 记录观测和动作
```

## 📸 可视化界面

### 多相机网格显示
- 自动检测相机数量
- 2相机 → 1行2列布局
- 实时显示所有相机视图
- 叠加文字: Episode编号、Stage、录制状态

### 窗口信息
```
Episode: 0, Stage: 0, Recording!
├─────────┬─────────┤
│ Camera 0│ Camera 1│
│         │         │
└─────────┴─────────┘
```

## 🔧 高级配置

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

### 使用单相机显示
```bash
python my_real_robot_force.py \
    -o demo_data \
    --robot_ip 192.168.3.4 \
    --multi_camera_vis False \
    --vis_camera_idx 0  # 只显示相机0
```

### 初始化关节位置
```bash
python my_real_robot_force.py \
    -o demo_data \
    --robot_ip 192.168.3.4 \
    -j  # 启动时移动到初始关节位置
```

## 📊 数据检查

### 检查观测数据
```bash
python check_zarr_data.py demo_data_*/replay_buffer.zarr
```

期望输出：
```
Episode 0: 50 samples
Data keys: ['camera_0', 'camera_1', 'robot_eef_pose', ...]
  camera_0: shape=(50, 640, 480, 3)
  camera_1: shape=(50, 640, 480, 3)
  robot_joint: shape=(50, 6)
  robot_gripper: shape=(50,)
  tactile_diff_0: shape=(50, 700, 400, 3)
  tactile_diff_1: shape=(50, 700, 400, 3)
  action: shape=(50, 7)
```

### 检查120Hz TCP力数据
```bash
python check_tcp_force_data.py demo_data_*/tcp_force/tcp_force_data.zarr
```

期望输出：
```
Total samples: 600  # 5秒 × 120Hz
Average frequency: 118.5Hz
Force statistics: [Fx, Fy, Fz, Mx, My, Mz]
```

## ⚠️ 注意事项

### 安全提示
1. **首次运行**: 建议使用 `-j` 参数初始化关节位置
2. **急停**: 随时可以按机器人上的急停按钮
3. **工作空间**: 确保机器人周围没有障碍物
4. **测试模式**: SmallArm当前为伪数据模式，不需要实际硬件

### 故障排查

#### 问题1: GUI窗口无法显示
```bash
# 设置显示环境变量
export DISPLAY=:0

# 或使用headless版本
python my_real_robot_force_headless.py ...
```

#### 问题2: 相机初始化失败
```bash
# 检查相机连接
python -c "from diffusion_policy.real_world.multi_realsense import SingleRealsense; print(SingleRealsense.get_connected_devices_serial())"

# 杀死占用进程
pkill -9 -f realsense
```

#### 问题3: 机器人连接失败
```bash
# 测试网络连接
ping 192.168.3.4

# 检查RTDE端口
nc -zv 192.168.3.4 30004
```

#### 问题4: 触觉传感器失败
```bash
# 检查USB设备
lsusb | grep -i xense

# 程序会自动处理触觉传感器失败，继续运行
```

## 📈 性能优化

### 减少延迟
```bash
# 降低command_latency
python my_real_robot_force.py ... --command_latency 0.005
```

### 提高录制质量
```bash
# 修改video_crf (较低=更高质量)
# 需要在代码中修改: video_crf=15
```

### 降低CPU占用
```bash
# 使用单相机
python my_real_robot_force.py ... --multi_camera_vis False
```

## 🎯 典型工作流程

### 收集演示数据
```bash
# 1. 启动程序
bash run_interactive_demo.sh

# 2. 等待初始化完成
# 看到 "Ready!" 提示

# 3. 收集多个episodes
# 按C → 执行任务 → 按S (重复)

# 4. 退出
# 按Q

# 5. 检查数据
python check_zarr_data.py demo_data_*/replay_buffer.zarr
python check_tcp_force_data.py demo_data_*/tcp_force/tcp_force_data.zarr
```

### 数据后处理
```python
import zarr
import numpy as np

# 加载数据
store = zarr.open('demo_data_*/replay_buffer.zarr', 'r')

# 查看数据
print("Episodes:", store.attrs['episode_ends'])
print("Camera 0:", store['data']['camera_0'].shape)
print("Actions:", store['data']['action'].shape)

# 提取某个episode
episode_0_end = store.attrs['episode_ends'][0]
camera_0_ep0 = store['data']['camera_0'][:episode_0_end]
actions_ep0 = store['data']['action'][:episode_0_end]
```

## 📞 技术支持

配置文件：
- 相机配置: `CAMERA_CONFIG.md`
- TCP力配置: `TCP_FORCE_FREQUENCY_CONFIG.md`
- 测试脚本: `test_dual_cameras.py`

## 📅 更新日志

- 2025-10-16: 添加交互式数据收集功能
- 2025-10-16: 配置双D435相机支持
- 2025-10-16: 实现120Hz TCP力独立记录
- 2025-10-16: 启用机器人关节控制
