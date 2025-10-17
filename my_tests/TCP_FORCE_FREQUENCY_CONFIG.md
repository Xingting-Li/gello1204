# TCP力传感器频率配置说明

## 📊 当前配置
- **默认频率**: 120Hz
- **实际采样频率**: ~118Hz
- **数据存储**: tcp_force_data.zarr

## 🔧 如何修改120Hz频率？

### 方法1：修改默认值（推荐）

#### 文件1: `my_real_env_force.py` (第304行)
```python
def __init__(self,
    ...
    tcp_force_log_frequency=120,  # ← 修改这里的默认值
    ...
):
```

#### 文件2: `rtde_interpolation_controller_force.py` (第56行)
```python
def __init__(self,
    ...
    tcp_force_log_frequency=120,  # ← 修改这里的默认值
    ...
):
```

### 方法2：运行时指定参数

在创建 `RealEnv` 时传入参数：

```python
env = RealEnv(
    output_dir='output',
    robot_ip='192.168.3.4',
    tcp_force_log_dir='output/tcp_force',
    tcp_force_log_frequency=200,  # ← 自定义频率（例如200Hz）
)
```

### 方法3：修改测试脚本

在 `my_real_robot_force_headless.py` 中添加命令行参数：

```python
parser.add_argument('--tcp_force_freq', type=int, default=120,
                    help='TCP force logging frequency (Hz)')
```

然后在创建env时使用：
```python
env = RealEnv(
    ...
    tcp_force_log_frequency=args.tcp_force_freq,
    ...
)
```

## 📈 频率范围建议

| 频率 | 适用场景 | 数据量 | 性能影响 |
|------|---------|--------|---------|
| 50Hz | 慢速任务、调试 | 小 | 低 |
| 100Hz | 一般接触任务 | 中 | 中 |
| **120Hz** | **推荐（默认）** | 中 | 中 |
| 200Hz | 快速接触任务 | 大 | 中 |
| 500Hz | 极高精度研究 | 很大 | 高 |

## ⚠️ 注意事项

1. **实际频率会略低于目标频率**
   - 120Hz设置 → 实际~118Hz
   - 原因：系统调度、网络延迟等因素

2. **频率上限**
   - UR机器人RTDE接口理论上限：500Hz
   - 实际稳定上限：~450Hz
   - 推荐范围：100-200Hz

3. **数据量估算**
   - 120Hz × 60秒 = 7200个样本
   - 每样本48字节（6个float64）
   - 1分钟数据 ≈ 345KB

4. **与其他传感器的关系**
   - 相机：30Hz
   - 触觉传感器：30Hz
   - 夹爪：100Hz (后台线程)
   - 机器人控制：125Hz (主循环)
   - **TCP力：120Hz (独立线程)** ← 独立不受其他限制

## 🚀 快速测试

修改频率后，运行测试：

```bash
# 使用默认120Hz
bash run_with_tcp_force.sh

# 检查实际频率
python check_tcp_force_data.py <output>/tcp_force/tcp_force_data.zarr
```

输出示例：
```
Average frequency: 118.51Hz  # 应该接近你设置的频率
```

## 📝 历史记录

- 2025-10-16: 从主循环(41Hz)改为独立线程(120Hz) ✅
- 初始设计：主循环采样，受ring_buffer限制 ❌
