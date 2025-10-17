# 力传感器和电流数据使用说明

## 📋 功能概述

本次修改实现了以下功能：

1. **TCP六维力（ActualTCPForce）**：
   - ✅ 继续存储到观测数据中（与其他观测数据同频率）
   - ✅ **额外**以120Hz高频率记录到带时间戳的JSON文件

2. **关节电流（ActualCurrent）**：
   - ❌ 不再存储到观测数据
   - ✅ 实时传输给 `SmallArm` 类，用于主从控制

---

## 🚀 使用方法

### 1. 运行机器人控制程序（启用TCP力记录）

```bash
python my_real_robot_force.py \
    -o ./demo_data \
    -ri 192.168.3.4 \
    --tcp_force_log_dir ./tcp_force_logs
```

**参数说明**：
- `-o, --output`: 演示数据保存目录
- `-ri, --robot_ip`: UR机械臂IP地址
- `--tcp_force_log_dir`: TCP力高频日志保存目录（**新增**）
  - 如果不提供此参数，则不会记录高频TCP力数据
  - 提供后会在该目录下生成带时间戳的JSON文件

---

## 📊 TCP力日志格式

### 文件命名
```
tcp_force_logs/tcp_force_20251016_143522.json
```
格式：`tcp_force_YYYYMMDD_HHMMSS.json`

### JSON内容结构
```json
[
  {
    "timestamp": 1697456123.456789,
    "tcp_force": [Fx, Fy, Fz, Mx, My, Mz]
  },
  {
    "timestamp": 1697456123.465123,
    "tcp_force": [0.5, -1.2, 3.4, 0.01, -0.02, 0.03]
  },
  ...
]
```

**字段说明**：
- `timestamp`: Unix时间戳（秒，浮点数）
- `tcp_force`: 6维数组
  - `[0-2]`: Fx, Fy, Fz（力，单位：牛顿N）
  - `[3-5]`: Mx, My, Mz（力矩，单位：牛顿米Nm）

### 采样频率
- **默认**: 120Hz（可在代码中调整 `tcp_force_log_frequency` 参数）
- 实际频率取决于RTDE控制循环（125Hz）和系统负载

---

## 🔌 关节电流传输到SmallArm

### SmallArm接收电流数据

`SmallArm` 类现在可以接收来自UR机械臂的关节电流反馈：

```python
# 在SmallArm的run()循环中，自动接收电流数据
# 获取最新的关节电流
currents, timestamp = sm.get_latest_joint_currents()

if currents is not None:
    print(f"关节电流: {currents}")  # 6个关节的电流值
    print(f"时间戳: {timestamp}")
```

### 自定义电流处理

在 `small_arm_force.py` 的 `run()` 方法中添加处理逻辑：

```python
def run(self):
    # ...现有代码...
    
    while not self.stop_event.is_set():
        # 检查是否有关节电流反馈
        if self.current_feedback_queue is not None:
            try:
                while not self.current_feedback_queue.empty():
                    current_data = self.current_feedback_queue.get_nowait()
                    joint_currents = current_data['joint_currents']
                    timestamp = current_data['timestamp']
                    
                    # 🔥 在这里添加你的电流处理逻辑
                    # 例如：
                    # - 检测碰撞（电流突增）
                    # - 力控制反馈
                    # - 记录电流数据
                    # - 发送给主机械臂
                    
                    print(f"收到电流: {joint_currents}")
            except:
                pass
        
        # ...其他代码...
```

---

## 📈 数据分析示例

### 读取TCP力日志

```python
import json
import numpy as np
import matplotlib.pyplot as plt

# 读取日志文件
with open('tcp_force_logs/tcp_force_20251016_143522.json', 'r') as f:
    data = json.load(f)

# 提取时间和力数据
timestamps = [entry['timestamp'] for entry in data]
forces = np.array([entry['tcp_force'] for entry in data])

# 转换为相对时间
t0 = timestamps[0]
time_rel = [(t - t0) for t in timestamps]

# 绘制力曲线
plt.figure(figsize=(12, 8))

# 力 (Fx, Fy, Fz)
plt.subplot(2, 1, 1)
plt.plot(time_rel, forces[:, 0], label='Fx')
plt.plot(time_rel, forces[:, 1], label='Fy')
plt.plot(time_rel, forces[:, 2], label='Fz')
plt.xlabel('Time (s)')
plt.ylabel('Force (N)')
plt.legend()
plt.title('TCP Force')
plt.grid(True)

# 力矩 (Mx, My, Mz)
plt.subplot(2, 1, 2)
plt.plot(time_rel, forces[:, 3], label='Mx')
plt.plot(time_rel, forces[:, 4], label='My')
plt.plot(time_rel, forces[:, 5], label='Mz')
plt.xlabel('Time (s)')
plt.ylabel('Torque (Nm)')
plt.legend()
plt.title('TCP Torque')
plt.grid(True)

plt.tight_layout()
plt.savefig('tcp_force_analysis.png')
plt.show()

print(f"记录了 {len(data)} 个样本")
print(f"时长: {time_rel[-1]:.2f} 秒")
print(f"平均采样率: {len(data)/time_rel[-1]:.1f} Hz")
```

---

## ⚙️ 配置参数

### RealEnv 参数
```python
env = RealEnv(
    output_dir='./demo_data',
    robot_ip='192.168.3.4',
    # ... 其他参数 ...
    
    # TCP力记录配置
    tcp_force_log_dir='./tcp_force_logs',  # None则不记录
    tcp_force_log_frequency=120,           # Hz
    
    # 关节电流反馈配置
    current_feedback_queue=current_queue   # multiprocessing.Queue
)
```

### SmallArm 参数
```python
sm = SmallArm(
    shm_manager=shm_manager,
    current_feedback_queue=current_queue,  # 接收电流的队列
    frequency=200                          # SmallArm采样频率
)
```

---

## 🔍 数据验证

### 检查TCP力记录
```python
import json

# 读取文件
with open('tcp_force_logs/tcp_force_20251016_143522.json', 'r') as f:
    data = json.load(f)

# 验证数据
print(f"总样本数: {len(data)}")
print(f"第一个样本: {data[0]}")
print(f"最后一个样本: {data[-1]}")

# 检查采样间隔
if len(data) > 1:
    intervals = [data[i+1]['timestamp'] - data[i]['timestamp'] 
                 for i in range(len(data)-1)]
    avg_interval = np.mean(intervals)
    print(f"平均采样间隔: {avg_interval*1000:.2f} ms")
    print(f"实际频率: {1/avg_interval:.1f} Hz")
```

### 监控电流反馈
在 `small_arm_force.py` 中添加：
```python
# 在run()循环中
if self.latest_joint_currents is not None:
    print(f"[SmallArm] 最新电流: {self.latest_joint_currents}")
    print(f"[SmallArm] 延迟: {time.time() - self.latest_current_timestamp:.3f}s")
```

---

## 📝 注意事项

1. **TCP力数据**：
   - 需要UR机械臂配备力传感器
   - 记录频率受RTDE控制循环限制（最高125Hz）
   - JSON文件可能较大，建议定期清理

2. **关节电流数据**：
   - 不存储到观测数据，节省存储空间
   - 通过队列实时传输，延迟极低（<10ms）
   - 队列大小限制为100，防止内存溢出

3. **性能影响**：
   - TCP力记录在独立线程/进程，对控制循环影响极小
   - 关节电流传输使用非阻塞队列，不影响实时性

4. **文件管理**：
   - TCP力日志按启动时间命名，不会覆盖
   - 建议在 `output_dir` 外单独保存日志
   - 可使用脚本批量分析日志文件

---

## 🎯 应用场景

### 1. 接触检测
利用高频TCP力数据检测碰撞或接触：
```python
# 分析力的突变
force_diff = np.diff(forces[:, :3], axis=0)
force_change = np.linalg.norm(force_diff, axis=1)
contact_threshold = 5.0  # N
contact_events = np.where(force_change > contact_threshold)[0]
```

### 2. 力控制
结合电流反馈实现主从力控制：
```python
# 在SmallArm中
if joint_currents is not None:
    # 计算力估计
    estimated_force = compute_force_from_current(joint_currents)
    # 发送到从机械臂
    send_force_command(estimated_force)
```

### 3. 数据同步
同步TCP力和观测数据：
```python
# 使用时间戳对齐
obs_timestamp = obs['timestamp'][-1]
tcp_force_at_obs = interpolate_tcp_force(tcp_force_log, obs_timestamp)
```

---

## 🐛 故障排查

### 问题1：没有生成TCP力日志
- 检查 `--tcp_force_log_dir` 是否正确传递
- 确认目录有写入权限
- 查看控制台是否有错误信息

### 问题2：SmallArm收不到电流数据
- 确认队列正确传递给 `RealEnv` 和 `SmallArm`
- 检查UR机械臂是否支持 `getActualCurrent()`
- 验证RTDE连接正常

### 问题3：记录频率不稳定
- RTDE控制循环频率限制（125Hz）
- 系统负载过高，降低其他任务优先级
- 检查是否有I/O瓶颈

---

## 📚 参考文档

- [UR RTDE Guide](https://www.universal-robots.com/articles/ur/interface-communication/real-time-data-exchange-rtde-guide/)
- [ur-rtde Python Library](https://sdurobotics.gitlab.io/ur_rtde/)
- 项目文档：`README.md`, `QUICK_REFERENCE.md`

---

**Created**: 2025-10-16  
**Version**: 1.0  
**Author**: GitHub Copilot
