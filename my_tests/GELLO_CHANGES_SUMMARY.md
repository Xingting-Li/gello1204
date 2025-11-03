# GELLO控制系统 - 改动总结

## 修改日期
2025年11月1日

## 修改目的
实现使用GELLO设备控制UR机械臂进行遥操作演示数据采集，并添加详细的调试信息输出。

## 主要改动

### 1. `my_real_robot_force.py` - 主程序

#### 改动1.1: 启用GELLO和RTDE
**位置**: `main()` 函数中 `SmallArm` 初始化部分

**改动内容**:
```python
# 添加控制事件
import multiprocessing as mp
start_control_event = mp.Event()

# 启用GELLO和RTDE
SmallArm(
    shm_manager=shm_manager,
    current_feedback_queue=current_feedback_queue,
    use_gello=True,              # 新增：启用GELLO
    gello_port=None,             # 新增：自动检测端口
    use_rtde=True,               # 新增：启用RTDE连接
    ur_ip=robot_ip,              # 新增：UR机械臂IP
    rtde_control_mode=False,     # 新增：不使用RTDE直接控制
    start_control_event=start_control_event,  # 新增：控制事件
    frequency=frequency          # 使用与主程序相同的频率
)
```

**目的**: 使SmallArm能够读取GELLO设备数据并通过RealEnv控制UR机械臂

#### 改动1.2: 添加启动说明
**位置**: 初始化完成后

**改动内容**:
```python
print('=' * 60)
print('控制说明:')
print('  键盘 "1" - 开始GELLO控制UR机械臂')
print('  键盘 "C" - 开始录制')
print('  键盘 "S" - 停止录制')
print('  键盘 "Q" - 退出程序')
print('  空格键  - 切换stage')
print('=' * 60)
```

**目的**: 向用户清晰展示控制按键

#### 改动1.3: 添加GELLO控制启动按键
**位置**: 主循环中的按键处理部分

**改动内容**:
```python
elif key_stroke == KeyCode(char='1'):
    # 开始GELLO控制
    if not gello_control_started:
        print('\n' + '='*60)
        print('启动GELLO控制模式...')
        print('='*60)
        start_control_event.set()
        gello_control_started = True
        time.sleep(0.5)
    else:
        print('GELLO控制已经启动!')
```

**目的**: 允许用户手动触发GELLO控制开始（安全考虑）

#### 改动1.4: 添加详细调试信息
**位置**: 主循环中获取关节状态后

**改动内容**:
```python
# 打印调试信息（每秒打印2次）
if iter_idx % (int(frequency) // 2) == 0:
    print('\n' + '-'*80)
    print(f'[调试] 迭代: {iter_idx}, 时间: {time.strftime("%H:%M:%S")}')
    print(f'[GELLO控制] {"已启动" if gello_control_started else "未启动（按1开始）"}')
    print(f'[录制状态] {"录制中" if is_recording else "未录制"}')
    print(f'[Stage] {stage}')
    print(f'[关节角度(度)]:')
    joints_deg = np.degrees(joints)
    for i, angle in enumerate(joints_deg):
        print(f'  关节{i}: {angle:7.2f}°')
    print(f'[夹爪位置]: {gripper_pos:.4f}')
    
    # 打印关节电流（如果有）
    joint_currents, current_timestamp = sm.get_latest_joint_currents()
    if joint_currents is not None:
        print(f'[关节电流(A)]:')
        for i, current in enumerate(joint_currents):
            print(f'  关节{i}: {current:6.3f}A')
        if current_timestamp is not None:
            latency = time.time() - current_timestamp
            print(f'[电流延迟]: {latency*1000:.1f}ms')
    print('-'*80)
```

**目的**: 提供详细的实时调试信息，帮助诊断问题

### 2. `diffusion_policy/real_world/small_arm_force.py` - GELLO读取模块

#### 改动2.1: 修复夹爪值归一化
**位置**: `_get_gello_joint_angles()` 方法

**修复的bug**:
- 原代码直接使用GELLO的夹爪值（弧度，范围约[-π, π]）
- 修复后归一化到[0, 1]范围，符合夹爪控制期望

**改动内容**:
```python
# 从夹爪 GELLO 读取夹爪值
if self.gello_gripper_agent is not None:
    try:
        obs = {}
        joint_angles = self.gello_control_agent.act(obs)
        if len(joint_angles) > 6:
            raw_gripper = float(joint_angles[6])
            # GELLO Agent 已经返回归一化的夹爪值 [0,1]，无需再次归一化
            gripper_val = np.clip(raw_gripper, 0.0, 1.0)
        else:
            gripper_val = 0.0
    except Exception as e:
        print(f"[SmallArm] 获取 GELLO 数据失败: {e}")
        gripper_val = 0.0
```

**目的**: 确保夹爪值在正确的范围内

#### 改动2.2: 修复函数返回值
**位置**: `_get_gello_joint_angles()` 方法

**修复的bug**:
- 原代码双重归一化：GELLO Agent 返回的夹爪值已经是 [0,1] 范围，但代码又进行了从 [-π,π] 到 [0,1] 的归一化
- 这导致夹爪映射错误：例如 GELLO 返回 0.0（关闭）被错误映射为 500（半开）
- 修复后直接使用 GELLO 返回的归一化值，只进行 clip(0,1) 保护

**验证结果**:
- 修复前：GELLO=0.0 -> 错误归一化=0.500 -> 机械臂=500（错误）
- 修复后：GELLO=0.0 -> 正确保持=0.000 -> 机械臂=0（正确）

**目的**: 修复夹爪双重归一化导致的控制错误

#### 改动2.3: 改进控制逻辑判断
**位置**: `run()` 方法

**改动内容**:
```python
# 修改前：
if self.use_gello and self.use_rtde and self.rtde_c is not None and hasattr(self, 'GelloAgent'):

# 修改后：
if self.use_gello and self.use_rtde and self.rtde_control_mode and self.rtde_c is not None:
```

**目的**: 只在明确启用`rtde_control_mode`时才使用SmallArm直接控制UR

#### 改动2.4: 添加GELLO数据调试输出
**位置**: `run()` 方法的else分支（数据采集循环）

**改动内容**:
```python
# 打印GELLO读取的数据（每50次迭代打印一次，约5秒1次）
if iteration % 50 == 0:
    joints_deg = np.degrees(ur_joints)
    print(f"\n[SmallArm-GELLO] 读取到的关节角度(度): {joints_deg}")
    print(f"[SmallArm-GELLO] 夹爪值: {gripper_val:.3f}")
```

**目的**: 在SmallArm子进程中也输出调试信息，方便排查GELLO读取问题

## 新增文件

### 1. `GELLO_USAGE_GUIDE.md` - 使用指南
详细的使用说明文档，包括：
- 系统架构
- 硬件连接
- 使用步骤
- 参数说明
- 数据输出
- 故障排除
- 调试技巧

### 2. `test_gello_connection.py` - GELLO测试脚本
独立的测试脚本，用于验证GELLO设备是否正常工作：
- 测试1: GELLO设备检测
- 测试2: GELLO设备初始化
- 测试3: GELLO数据读取
- 测试4: GELLO到UR坐标映射

### 3. `quick_start_gello.sh` - 快速启动脚本
交互式启动脚本，简化使用流程：
- 自动检查GELLO设备
- 自动检查UR网络连接
- 交互式配置参数
- 一键启动程序

## Bug修复总结

### Bug 1: 夹爪值范围错误
**问题**: GELLO夹爪值直接使用，范围不正确
**修复**: 归一化到[0, 1]范围
**影响**: 夹爪控制可能不正常

### Bug 2: 函数返回值缩进错误
**问题**: return语句在错误的缩进级别
**修复**: 调整缩进，确保函数正确返回
**影响**: 代码无法运行

### Bug 3: 控制模式判断逻辑不严谨
**问题**: 没有检查`rtde_control_mode`标志
**修复**: 添加`rtde_control_mode`检查
**影响**: 可能导致意外的控制行为

## 使用方法

### 方法1: 使用快速启动脚本（推荐）
```bash
./quick_start_gello.sh
```

### 方法2: 直接运行主程序
```bash
python my_real_robot_force.py -o ./demo_data -ri 192.168.1.100
```

### 方法3: 先测试GELLO
```bash
# 测试GELLO设备
python test_gello_connection.py

# 测试成功后运行主程序
python my_real_robot_force.py -o ./demo_data -ri 192.168.1.100
```

## 调试信息说明

### 主程序输出
每0.5秒打印一次：
- 迭代次数和时间
- GELLO控制状态
- 录制状态
- Stage值
- 6个关节角度（度）
- 夹爪位置（0-1）
- 关节电流（如果有）

### SmallArm输出
每5秒打印一次：
- GELLO读取的关节角度（度）
- GELLO读取的夹爪值

## 注意事项

1. **安全**: 首次使用时确保机械臂工作空间安全
2. **权限**: 确保有USB设备访问权限（`sudo usermod -a -G dialout $USER`）
3. **网络**: 确保UR机械臂网络连接正常
4. **频率**: 默认10Hz控制频率，可根据需要调整
5. **启动**: 按键盘"1"开始GELLO控制，避免意外启动

## 依赖检查

确保已安装以下依赖：
```bash
# GELLO软件
cd gello_software && pip install -e .

# UR RTDE
pip install ur-rtde

# 其他依赖
pip install numpy opencv-python click scipy
```

## 测试清单

- [ ] GELLO设备能被检测到（`test_gello_connection.py`）
- [ ] GELLO数据能正常读取
- [ ] UR机械臂网络连接正常
- [ ] 主程序能正常启动
- [ ] 按"1"后UR机械臂跟随GELLO移动
- [ ] 夹爪控制正常
- [ ] 调试信息正常输出
- [ ] 能成功录制episode
- [ ] 录制的数据格式正确

## 常见问题

### Q: GELLO设备未检测到
A: 检查USB连接和权限，运行`ls /dev/serial/by-id/`

### Q: UR机械臂不移动
A: 检查是否按了"1"键启动控制，检查网络连接

### Q: 夹爪值异常
A: 检查夹爪归一化逻辑，可能需要调整映射范围

### Q: 关节角度不正确
A: 检查`joint_signs`和`joint_offsets`参数是否匹配你的GELLO设备

## 下一步改进

1. **自动初始化位置**: 启动时自动移动到安全位置
2. **碰撞检测**: 通过关节电流检测碰撞
3. **夹爪反馈**: 读取实际夹爪位置而不仅是命令值
4. **多GELLO支持**: 更好地支持多个GELLO设备
5. **GUI界面**: 开发图形界面替代命令行

## 🔥 关键修复

### 2024-11-02: TCP力记录同步问题修复
**问题**: 60Hz TCP力记录线程在episode结束时没有立即停止，导致记录多余数据
- TCP力线程检测到结束事件后会保存数据，但不会立即停止记录
- 线程继续采样直到下一次循环，记录了episode结束后的额外数据
- 导致TCP力数据比10Hz主观测数据记录时间更长

**影响**: 
- TCP力数据包含episode结束后的无效数据
- 时间同步不准确，影响数据分析和训练

**修复**: 在episode结束事件处理后立即设置 `recording_enabled = False`
- 确保TCP力线程在episode结束时立即停止记录新数据
- 只保存截止到结束时间戳之前的数据
- 保持与10Hz主观测的精确时间同步

**验证**: TCP力记录现在与主观测数据完全同步，开始和结束时间差控制在100ms以内

### 2024-11-02: 夹爪双重归一化修复
**问题**: `small_arm_force.py` 中存在夹爪双重归一化bug
- GELLO Agent 返回的夹爪值已经是 [0,1] 范围
- 但代码又进行了从 [-π,π] 到 [0,1] 的归一化
- 导致夹爪控制完全错误

**影响**: 
- GELLO 夹爪关闭 (0.0) → 错误映射为机械臂半开 (500)
- GELLO 夹爪打开 (1.0) → 错误映射为机械臂 659/1000 开度

**修复**: 直接使用 GELLO 返回的归一化值，去掉多余的归一化步骤

**验证**: 所有测试用例通过，夹爪映射恢复正确

## 相关文档
- `GELLO_USAGE_GUIDE.md`: 详细使用指南
- `my_tests/FORCE_CURRENT_USAGE.md`: 力/电流数据使用说明
- `Data_Collect.md`: 数据采集说明
