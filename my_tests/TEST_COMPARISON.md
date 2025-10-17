# 触觉传感器测试脚本对比说明

## 两个测试脚本的区别

### 1. `test_tactile_integration.py` - 基础功能测试
**测试范围**: `TactileSensorMonitor` 类（同步读取）

**测试内容**:
- ✓ 传感器库可用性检查
- ✓ 传感器初始化
- ✓ 同步数据读取
- ✓ 数据格式验证
- ✓ 采样频率测量
- ✓ 数据值范围统计

**特点**:
- 测试的是直接调用 `read_sensors()` 的同步方式
- **不涉及后台线程**
- 适合验证传感器硬件和基础SDK功能

**使用场景**:
```python
# 这个脚本测试的是这种用法
monitor = TactileSensorMonitor(sensor_ids=['OG000335', 'OG000410'])
data = monitor.read_sensors()  # 同步读取，会阻塞
```

---

### 2. `test_tactile_background_thread.py` - 后台线程系统测试 ⭐
**测试范围**: `RealEnv` 中的后台线程系统（我们刚实现的功能）

**测试内容**:
- ✓ 后台线程启动和停止
- ✓ 历史缓冲区数据累积
- ✓ 时间戳查询和插值
- ✓ 多线程并发访问安全性
- ✓ 查询性能测试

**特点**:
- **测试后台线程持续采集数据**
- **测试线程安全的缓冲区访问**
- **测试时间戳对齐和插值**
- 模拟了 `RealEnv` 的实际使用方式

**使用场景**:
```python
# 这个脚本测试的是这种用法（类似RealEnv的实现）
test = SimpleTactileThreadTest()
test._start_tactile_monitor()  # 启动后台线程

# 后台线程以30Hz持续采集数据
# 主线程可以随时查询历史数据
time.sleep(2)  # 模拟机器人控制循环

# 非阻塞查询，获取指定时间的数据
data = test._get_tactile_data_at_time(timestamp)

test._stop_tactile_monitor()  # 停止后台线程
```

---

## 推荐测试顺序

### 第一步: 测试基础功能
```bash
python test_tactile_integration.py
```
**目的**: 确认传感器硬件和SDK工作正常

**预期结果**:
- 所有5个测试应该通过
- 采样频率应该在 10-30 Hz 范围内
- 传感器数据形状应该正确 (diff: 16x16, force: 3)

---

### 第二步: 测试后台线程系统 ⭐ 
```bash
python test_tactile_background_thread.py
```
**目的**: 验证我们刚实现的后台线程系统

**预期结果**:
- Test 1: 线程应该能正常启动和停止
- Test 2: 5秒应该累积约150个样本（30Hz * 5s）
- Test 3: 时间戳查询应该返回正确的数据
- Test 4: 并发读取应该无错误
- Test 5: 查询时间应该 < 1ms

**关键指标**:
```
✓ 缓冲区大小: 100-200 个样本（5秒测试）
✓ 查询性能: < 1ms per query
✓ 无线程安全问题
✓ 数据时间跨度正确
```

---

## 如何判断后台线程系统是否正常工作

### ✅ 成功的标志:

1. **线程独立运行**
   ```
   [Thread] 后台监控线程已启动
   [Thread] 已收集 30 个样本，缓冲区大小: 30
   [Thread] 已收集 60 个样本，缓冲区大小: 60
   ```

2. **缓冲区持续增长**
   ```
   1s: 缓冲区大小 = 28, 时间跨度 = 0.93s
   2s: 缓冲区大小 = 58, 时间跨度 = 1.93s
   3s: 缓冲区大小 = 88, 时间跨度 = 2.93s
   ```

3. **查询不阻塞主线程**
   ```
   平均查询时间: 0.123ms
   查询速率: 8130.1 queries/sec
   ```

4. **无并发错误**
   ```
   ✓ PASSED: 无线程安全问题 (总共 300 次并发读取)
   ```

### ❌ 失败的标志:

- 缓冲区大小始终为 0 → 后台线程没有运行
- 查询时间 > 10ms → 锁竞争严重
- 出现 "RuntimeError" 或 "threading" 错误 → 线程安全问题
- 线程无法停止 → 事件管理有问题

---

## 与 RealEnv 实际使用的对比

### SimpleTactileThreadTest (测试类)
```python
test = SimpleTactileThreadTest()
test._start_tactile_monitor()
data = test._get_tactile_data_at_time(timestamp)
test._stop_tactile_monitor()
```

### RealEnv (实际生产代码)
```python
env = RealEnv(...)
env.start()  # 内部调用 _start_tactile_monitor()

obs = env.get_obs()  # 内部调用 _get_tactile_data_at_time()
# obs['tactile_diff_0'], obs['tactile_force_0'] 等

env.stop()  # 内部调用 _stop_tactile_monitor()
```

**两者使用相同的核心机制**:
- ✓ 后台线程持续采集
- ✓ 线程安全的历史缓冲区
- ✓ 时间戳对齐和查询
- ✓ 非阻塞数据访问

---

## 总结

| 测试脚本 | 测试内容 | 是否测试线程 | 推荐使用场景 |
|---------|---------|-------------|-------------|
| `test_tactile_integration.py` | TactileSensorMonitor 基础功能 | ❌ 否 | 硬件和SDK验证 |
| `test_tactile_background_thread.py` | 后台线程系统 | ✅ **是** | **验证新实现的线程系统** |

**回答您的问题**:
- ✅ **`test_tactile_background_thread.py` 可以测试后台线程系统**
- ❌ **`test_tactile_integration.py` 不能测试后台线程系统**

建议先运行 `test_tactile_integration.py` 确保硬件正常，然后运行 `test_tactile_background_thread.py` 验证线程系统。
