# 夹爪时序同步和状态记录 - 方案B实现说明

## 概述

本方案实现了夹爪位置的准确记录，通过后台线程持续采样夹爪位置，并在获取观测数据时根据时间戳对齐，确保记录的夹爪位置与机器人状态完全同步。

## 核心特性

1. **后台持续采样**：独立线程以 100 Hz 采样夹爪位置
2. **历史缓冲区**：保存最近 1000 个样本（约 10 秒历史）
3. **时间戳对齐**：根据机器人时间戳查找最接近的夹爪位置
4. **线程安全**：使用锁保护共享数据结构
5. **自动管理**：随 RealEnv 启动/停止自动管理监控线程

## 实现细节

### 1. 数据结构

```python
self.gripper_history = deque(maxlen=1000)  # 循环缓冲区
self.gripper_lock = threading.Lock()        # 线程锁
self.gripper_monitor_thread = None          # 监控线程
self.gripper_monitor_stop = threading.Event()  # 停止信号
```

每个历史记录包含：
```python
{
    'timestamp': float,  # 采样时间（time.time()）
    'position': float    # 夹爪位置（0-1000）
}
```

### 2. 监控线程

`_gripper_monitor_loop()` 持续运行：
- 读取夹爪位置：`gripper.read_pos()`
- 记录时间戳：`time.time()`
- 添加到历史缓冲区
- 采样间隔：10ms（100 Hz）

### 3. 时间戳对齐

`_get_gripper_position_at_time(target_time)`:
- 在历史缓冲区中查找最接近 `target_time` 的样本
- 使用线性搜索找到时间差最小的记录
- 如果没有历史记录，读取当前位置

### 4. 观测数据生成

在 `get_obs()` 中：
```python
# 为每个机器人时间戳获取对应的夹爪位置
gripper_positions = []
for ts in robot_timestamps:
    gripper_pos = self._get_gripper_position_at_time(ts)
    gripper_positions.append(gripper_pos)
robot_obs_raw['robot_gripper'] = np.array(gripper_positions)
```

### 5. 夹爪控制记录

在 `exec_joint_actions()` 中执行夹爪命令时：
```python
self.gripper.set_pos(gripper_pos)
actual_time = time.time()  # 记录实际执行时间
with self.gripper_lock:
    self.gripper_history.append({
        'timestamp': actual_time,
        'position': gripper_pos
    })
```

## 工作流程

```
启动 RealEnv
    ↓
启动夹爪监控线程
    ↓
[监控线程] 持续以 100 Hz 采样夹爪位置 → 添加到 gripper_history
    ↓
[主线程] get_obs() 调用时：
    - 获取机器人时间戳数组（125 Hz）
    - 为每个时间戳查找最近的夹爪位置
    - 组装观测数据
    ↓
[主线程] exec_joint_actions() 调用时：
    - 执行夹爪命令
    - 记录执行时间和位置到 gripper_history
    ↓
停止 RealEnv
    ↓
停止夹爪监控线程
```

## 时序精度

- **采样率**：100 Hz（每 10ms 一次）
- **时间戳精度**：< 5ms（平均误差）
- **最大延迟**：10ms（采样间隔）
- **历史时长**：~10 秒（1000 样本 @ 100 Hz）

## 优点

✓ **准确性高**：每个观测时间戳都有对应的夹爪位置  
✓ **实现适中**：仅需一个后台线程，代码简洁  
✓ **性能影响小**：100 Hz 采样不会影响主控制循环  
✓ **鲁棒性好**：即使夹爪通信失败，也不影响主控制  
✓ **易于调试**：可以检查 `gripper_history` 查看历史数据

## 注意事项

1. **夹爪通信延迟**：AG95 串口通信有约 5-10ms 延迟，已被记录在时间戳中
2. **缓冲区大小**：1000 个样本足够覆盖典型的 episode 长度
3. **线程安全**：所有访问 `gripper_history` 的操作都使用锁保护
4. **异常处理**：夹爪读取失败时会打印错误但不会中断系统

## 测试

运行测试脚本验证系统：
```bash
python test_gripper_monitor.py
```

测试内容：
- 缓冲区基本功能
- 时间戳对齐算法
- 监控循环模拟

## 使用示例

系统会自动运行，无需手动操作：

```python
with RealEnv(output_dir=..., robot_ip=...) as env:
    # 夹爪监控自动启动
    
    obs = env.get_obs()
    # obs['robot_gripper'] 包含准确的时间对齐的夹爪位置
    
    env.exec_joint_actions(
        joints=...,
        gripper=np.array([gripper_pos])
    )
    # 夹爪位置自动记录到历史缓冲区

# 退出时夹爪监控自动停止
```

## 与方案A、C的对比

| 特性 | 方案A（简单） | 方案B（推荐）✓ | 方案C（完美） |
|------|--------------|---------------|--------------|
| 实现复杂度 | 简单 | 适中 | 复杂 |
| 时序精度 | 低（立即执行） | 高（5-10ms） | 完美（<1ms） |
| 记录准确性 | 低（单一值） | 高（时间对齐） | 完美 |
| 性能影响 | 无 | 很小 | 中等 |
| 维护成本 | 低 | 中 | 高 |

## 故障排查

**问题：gripper_history 为空**
- 检查监控线程是否启动：`self.gripper_monitor_thread.is_alive()`
- 检查夹爪连接：确保 `/dev/ttyUSB0` 可访问

**问题：时间戳不匹配**
- 检查系统时钟是否同步
- 确认 `time.time()` 在所有模块中使用一致

**问题：性能下降**
- 降低采样率（修改 `time.sleep(0.01)` 为更大值）
- 减小缓冲区大小（修改 `maxlen=1000`）

## 未来改进

- [ ] 使用线性插值而非最近邻
- [ ] 添加时间戳有效性检查
- [ ] 支持多夹爪系统
- [ ] 添加采样率自适应调整
