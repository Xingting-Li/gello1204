# 触觉传感器集成文档

## 概述
本文档描述了如何将双触觉传感器(xensesdk)集成到diffusion_policy数据采集流程中。

## 传感器信息
- **传感器型号**: xensesdk OG系列
- **传感器ID**: 
  - Sensor 0: OG000335
  - Sensor 1: OG000410
- **数据类型**:
  - `diff`: 差分图像(ndarray, 形状取决于传感器分辨率)
  - `res_force`: 6维合力 [Fx, Fy, Fz, Mx, My, Mz]

## 架构设计

### 1. TactileSensorMonitor 类
位置: `diffusion_policy/real_world/my_real_env.py`

```python
class TactileSensorMonitor:
    """Non-blocking tactile sensor monitor with dual sensors"""
    
    def __init__(self, sensor_ids=['OG000335', 'OG000410'])
    def read_sensors()  # 读取两个传感器的数据
    def get_data_at_time(target_time)  # 获取特定时间戳的数据
    def release()  # 释放传感器资源
```

**特点**:
- 同时管理两个触觉传感器
- 线程安全(使用threading.Lock)
- 优雅的错误处理(如果传感器不可用)
- 自动在__init__中进行可用性检查

### 2. 数据流集成

#### RealEnv初始化
```python
# 在RealEnv.__init__中
self.tactile_monitor = None
if Sensor is not None:
    try:
        self.tactile_monitor = TactileSensorMonitor(
            sensor_ids=['OG000335', 'OG000410']
        )
    except Exception as e:
        print(f"⚠ Tactile sensors not available: {e}")
```

#### 数据收集 (get_obs)
```python
# 在get_obs()中添加触觉数据
if self.tactile_monitor is not None:
    tactile_data = self.tactile_monitor.read_sensors()
    
    # 添加到robot_obs_raw字典:
    # - tactile_diff_0: Sensor 0 差分图
    # - tactile_force_0: Sensor 0 六维力
    # - tactile_diff_1: Sensor 1 差分图
    # - tactile_force_1: Sensor 1 六维力
```

**时间戳对齐策略**:
- 触觉传感器采样频率 ~10-30 Hz
- 机器人状态采样频率 125 Hz
- 使用`np.tile`重复触觉数据以匹配机器人时间戳数量
- 每个机器人时间戳使用最新的触觉读数

#### 资源释放
```python
# 在RealEnv.stop()中
if self.tactile_monitor is not None:
    self.tactile_monitor.release()
```

## 数据格式

### 观测数据结构
```python
obs_data = {
    # 相机数据
    'camera_0': ndarray (n_obs_steps, H, W, 3),
    
    # 机器人状态
    'robot_eef_pose': ndarray (n_obs_steps, 6),
    'robot_joint': ndarray (n_obs_steps, 6),
    'robot_gripper': ndarray (n_obs_steps, 1),
    
    # 触觉传感器数据 (新增)
    'tactile_diff_0': ndarray (n_obs_steps, H_tactile, W_tactile),
    'tactile_force_0': ndarray (n_obs_steps, 6),
    'tactile_diff_1': ndarray (n_obs_steps, H_tactile, W_tactile),
    'tactile_force_1': ndarray (n_obs_steps, 6),
    
    'timestamp': ndarray (n_obs_steps,)
}
```

### 维度说明
- `n_obs_steps`: 观测历史步数(默认2)
- `tactile_diff`: 触觉差分图(形状取决于传感器)
- `tactile_force`: [Fx, Fy, Fz, Mx, My, Mz] 六维力/力矩

## 依赖项

### xensesdk 安装
```bash
# 假设xensesdk已通过pip安装
pip install xensesdk
```

### 导入处理
```python
# 优雅的导入处理，支持缺失xensesdk的情况
Sensor = None
try:
    from xensesdk import Sensor  # type: ignore
except ImportError:
    print("⚠ Warning: xensesdk not found, tactile sensor features will be disabled")
    Sensor = None
```

## 使用示例

### 启动数据收集
```python
from diffusion_policy.real_world.my_real_env import RealEnv

env = RealEnv(
    output_dir='data/test_tactile',
    robot_ip='192.168.1.10',
    frequency=10,
    # ... 其他参数
)

env.start()

# 开始记录episode
env.start_episode()

# 收集观测数据
obs = env.get_obs()
print("Tactile diff 0 shape:", obs.get('tactile_diff_0', 'N/A'))
print("Tactile force 0:", obs.get('tactile_force_0', 'N/A'))

# 执行动作
env.exec_joint_actions(actions, stage='move')

# 结束episode
env.end_episode()

# 停止环境
env.stop()
```

### 遥操作脚本 (my_real_robot.py)
触觉数据会自动集成到遥操作脚本中，无需修改代码：

```python
python my_real_robot.py --robot_ip 192.168.1.10 --output data/my_demo
```

## 性能特性

### 采样频率对比
| 传感器类型 | 原始频率 | 对齐后频率 |
|-----------|---------|-----------|
| RealSense相机 | 30 FPS | 10 Hz |
| RTDE机器人状态 | 125 Hz | 10 Hz |
| AG95夹爪 | 49.1 Hz | 10 Hz |
| 触觉传感器 | ~10-30 Hz | 10 Hz |

### 时间戳对齐
- **策略**: 最新值重复(Last Value Hold)
- **实现**: 使用`np.tile`在时间维度上重复触觉数据
- **原因**: 触觉传感器频率低于机器人控制频率

## 配置训练

### YAML配置更新 (待实现)
需要更新训练配置以包含触觉数据：

```yaml
task:
  shape_meta:
    obs:
      # 现有配置
      camera_0:
        shape: [3, 84, 84]
        type: rgb
      robot_eef_pose:
        shape: [6]
      robot_joint:
        shape: [6]
      robot_gripper:
        shape: [1]
      
      # 新增触觉传感器配置
      tactile_diff_0:
        shape: [H_tactile, W_tactile]  # 根据实际传感器分辨率
        type: low_dim  # 或 'image' 如果作为图像处理
      tactile_force_0:
        shape: [6]
        type: low_dim
      tactile_diff_1:
        shape: [H_tactile, W_tactile]
        type: low_dim
      tactile_force_1:
        shape: [6]
        type: low_dim
```

## 故障排除

### 1. xensesdk导入失败
**症状**: "xensesdk not found"警告
**解决**:
```bash
pip install xensesdk
# 或检查xensesdk安装路径
```

### 2. 传感器初始化失败
**症状**: "Failed to initialize tactile sensors"
**检查**:
- 传感器ID是否正确
- USB连接是否正常
- 传感器驱动是否安装

### 3. 触觉数据缺失
**症状**: 观测数据中没有tactile_*键
**原因**: tactile_monitor为None(传感器不可用)
**检查**: 启动日志中的初始化信息

## 测试

### 单独测试触觉传感器
```bash
cd utils/xensesdk/Examples
python example_force.py
```

### 完整系统测试
```bash
python my_real_robot.py --robot_ip <ROBOT_IP> --output data/tactile_test
# 执行一个简单动作并检查保存的数据
```

### 验证数据保存
```python
import zarr
z = zarr.open('data/tactile_test/replay_buffer.zarr', 'r')
print(z['data'].keys())  # 应包含 tactile_diff_0, tactile_force_0, etc.
```

## 下一步

1. **确定触觉图像分辨率**: 运行测试获取实际diff形状
2. **更新YAML配置**: 添加触觉数据的shape_meta
3. **测试完整数据流**: 从采集到训练的完整流程
4. **优化存储**: 考虑触觉图像压缩以减少存储空间
5. **可视化**: 添加触觉数据的实时可视化

## 相关文件
- `diffusion_policy/real_world/my_real_env.py`: 主环境类和TactileSensorMonitor
- `my_real_robot.py`: 遥操作脚本(自动包含触觉数据)
- `utils/xensesdk/Examples/example_force.py`: 触觉传感器测试脚本
- `GRIPPER_MONITORING_OPTIMIZATION.md`: 夹爪监控优化文档(类似架构)

## 作者注释
触觉传感器集成采用与夹爪监控类似的架构模式：
- 非阻塞读取
- 线程安全
- 优雅降级(传感器不可用时自动禁用)
- 时间戳对齐

这种设计确保了系统的健壮性和可扩展性。
