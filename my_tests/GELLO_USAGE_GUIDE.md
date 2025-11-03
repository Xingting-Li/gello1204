# GELLO控制UR机械臂使用指南

## 概述
此系统使用GELLO设备来控制UR机械臂，并记录演示数据用于扩散策略训练。

## 系统架构
- **SmallArm进程**: 读取GELLO关节角度和夹爪值，通过共享内存传递给主进程
- **RealEnv**: 接收GELLO数据并通过RTDE控制UR机械臂
- **多相机录制**: 同时录制两个RealSense D435相机的视频
- **TCP力记录**: 记录机械臂末端力/力矩数据

## 硬件连接
1. **GELLO设备**: 通过USB连接到主机（自动检测端口）
2. **UR机械臂**: 通过以太网连接（需要IP地址）
3. **RealSense相机**: 通过USB 3.0连接

## 使用步骤

### 1. 启动程序
```bash
python my_real_robot_force.py -o <输出目录> --robot_ip <UR机械臂IP>
```

示例：
```bash
python my_real_robot_force.py -o ./demo_data_test -ri 192.168.1.100
```

### 2. 等待初始化
程序启动后会显示：
```
[SmallArm] 正在初始化控制 GELLO 设备...
[SmallArm] 控制 GELLO 设备初始化成功！
[SmallArm] 正在连接 UR 机械臂...
[SmallArm] UR 机械臂连接成功！
[SmallArm] 启动数据采集循环（仅读取GELLO/UR数据，不直接控制）...
Ready!
```

### 3. 控制说明
程序启动后会显示控制说明：
```
============================================================
控制说明:
  键盘 "1" - 开始GELLO控制UR机械臂
  键盘 "C" - 开始录制
  键盘 "S" - 停止录制
  键盘 "Q" - 退出程序
  空格键  - 切换stage
============================================================
```

### 4. 开始控制
按键盘 **"1"** 开始GELLO控制（注意：需要在终端窗口中按键，而不是OpenCV窗口）

### 5. 录制演示
- 按 **"C"** 开始录制一个episode
- 移动GELLO设备，UR机械臂会跟随移动
- 按 **"S"** 停止录制
- 可以重复录制多个episodes

### 6. 查看调试信息
程序会每隔约0.5秒打印调试信息：

```
--------------------------------------------------------------------------------
[调试] 迭代: 25, 时间: 14:32:15
[GELLO控制] 已启动
[录制状态] 录制中
[Stage] 0
[关节角度(度)]:
  关节0:    0.12°
  关节1:  -89.56°
  关节2:  -90.23°
  关节3:  -90.45°
  关节4:   89.78°
  关节5:   -0.34°
[夹爪位置]: 0.4532
[关节电流(A)]:
  关节0:  0.125A
  关节1:  0.234A
  关节2:  0.156A
  关节3:  0.089A
  关节4:  0.067A
  关节5:  0.045A
[电流延迟]: 12.3ms
--------------------------------------------------------------------------------
```

SmallArm也会定期打印GELLO读取的原始数据：
```
[SmallArm-GELLO] 读取到的关节角度(度): [0.12 -89.56 -90.23 -90.45 89.78 -0.34]
[SmallArm-GELLO] 夹爪值: 0.453
```

## 参数说明

### 命令行参数
- `--output, -o`: 演示数据保存目录（必需）
- `--robot_ip, -ri`: UR机械臂IP地址（必需）
- `--frequency, -f`: 控制频率（默认10Hz）
- `--tcp_force_frequency`: TCP力记录频率（默认60Hz）
- `--multi_camera_vis`: 是否显示所有相机（默认True）

### SmallArm参数
- `use_gello=True`: 启用GELLO设备
- `gello_port=None`: GELLO端口（None=自动检测）
- `use_rtde=True`: 启用RTDE连接UR（用于读取状态）
- `rtde_control_mode=False`: 不使用RTDE直接控制（使用RealEnv控制）
- `frequency=10`: 数据采集频率

## 数据输出

### 目录结构
```
<输出目录>/
├── replay_buffer.zarr/        # 演示数据
│   ├── data/
│   │   ├── action              # 动作数据（关节角度+夹爪）
│   │   ├── camera_0            # 相机0图像
│   │   ├── camera_1            # 相机1图像
│   │   ├── robot_eef_pose      # 末端位姿
│   │   ├── robot_tcp_force     # TCP力/力矩
│   │   └── ...
│   └── meta/
├── tcp_force_data.zarr/       # 高频TCP力数据（60Hz）
└── videos/                    # 录制的视频
    ├── episode_0_camera_0.mp4
    ├── episode_0_camera_1.mp4
    └── ...
```

## 故障排除

### GELLO设备未检测到
```
警告: 未找到 GELLO 设备端口，将使用伪数据模式
```
**解决方案**: 
- 检查USB连接
- 运行 `ls /dev/serial/by-id/` 确认设备是否连接
- 确保有USB设备访问权限：`sudo usermod -a -G dialout $USER`

### UR机械臂连接失败
```
[SmallArm] RTDE 连接失败: ...
```
**解决方案**:
- 确认UR机械臂IP地址正确
- 检查网络连接：`ping <UR_IP>`
- 确保UR机械臂已开机并处于远程控制模式

### 关节角度全为0
**可能原因**:
1. GELLO设备未初始化 - 等待更长时间
2. GELLO端口错误 - 手动指定端口
3. GELLO设备故障 - 检查硬件连接

### 夹爪值不正确
夹爪值应该在[0, 1]范围内：
- 0 = 完全打开
- 1 = 完全闭合

如果值异常，检查GELLO夹爪映射逻辑（在`_get_gello_joint_angles()`方法中）

## 调试技巧

### 1. 增加打印频率
修改 `my_real_robot_force.py` 中的打印频率：
```python
if iter_idx % (int(frequency) // 2) == 0:  # 改为更小的值，如 // 5
```

### 2. 查看GELLO原始数据
SmallArm会打印GELLO读取的原始关节角度（每5秒1次）

### 3. 检查关节电流
关节电流可以反映机械臂负载情况，异常电流可能表示碰撞或过载

### 4. 使用Python调试器
```bash
python -m pdb my_real_robot_force.py -o <dir> -ri <ip>
```

## 注意事项

1. **安全第一**: 
   - 确保UR机械臂工作空间内无障碍物
   - 随时准备按下急停按钮
   - 首次使用时降低速度

2. **GELLO映射**:
   - 代码使用了与`control_ur_with_gello3.py`相同的关节符号和偏移
   - 如果移动方向不对，检查`joint_signs`和`joint_offsets`

3. **录制质量**:
   - 保持稳定的操作速度
   - 避免突然的快速移动
   - 确保良好的光照条件

4. **数据管理**:
   - 定期备份演示数据
   - 使用有意义的输出目录名称
   - 删除失败的episodes（按Backspace）

## 高级配置

### 使用单个GELLO设备
如果只有一个GELLO（同时控制关节和夹爪）：
```python
SmallArm(
    use_gello=True,
    gello_port="/dev/serial/by-id/...",  # 指定端口
    ...
)
```

### 调整控制频率
```bash
python my_real_robot_force.py -o <dir> -ri <ip> -f 20  # 20Hz控制
```

### 禁用多相机可视化
```bash
python my_real_robot_force.py -o <dir> -ri <ip> --multi_camera_vis False
```

## 相关文件
- `my_real_robot_force.py`: 主程序
- `diffusion_policy/real_world/small_arm_force.py`: GELLO读取模块
- `diffusion_policy/real_world/my_real_env_force.py`: UR控制和数据记录模块
- `gello_software/`: GELLO软件库

## 联系支持
如有问题，请参考：
- 原始GELLO仓库: https://github.com/wuphilipp/gello_software
- Diffusion Policy仓库: https://github.com/real-stanford/diffusion_policy
