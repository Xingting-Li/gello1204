# TCP Force Episode切分修复说明

## 问题描述

之前采集的数据中，TCP force高频数据（60Hz）**没有按episode切分**，导致所有episode的力数据混在一起。

查看数据发现：
```python
tcp_root.attrs['episode_ends']  # 返回 [] 空列表
```

## 根本原因

TCP force logging线程是**完全独立**的后台线程，它：
1. 在独立的 `while` 循环中运行
2. 只监听 `tcp_force_log_stop` 事件（程序结束）
3. **从不检查episode结束事件**
4. 因此 `tcp_force_episode_ends` 列表始终为空

## 解决方案

添加了 `threading.Event` 机制在主控制流程和TCP force线程之间传递episode结束信号：

### 1. 添加episode结束事件
```python
self.tcp_force_episode_end_event = threading.Event()
```

### 2. 修改 end_episode() 方法
当用户按 'S' 停止录制时，触发事件：
```python
def end_episode(self):
    # 通知TCP force logging线程
    if hasattr(self, 'tcp_force_episode_end_event'):
        self.tcp_force_episode_end_event.set()
    # ... 其他逻辑
```

### 3. 修改 TCP force logging循环
在每次循环开始时检查事件：
```python
while not self.tcp_force_log_stop.is_set():
    # 检查episode结束
    if self.tcp_force_episode_end_event.is_set():
        # 写入buffer数据
        # 记录episode_ends
        # 保存到zarr attributes
        self.tcp_force_episode_end_event.clear()
    
    # 继续采样...
```

## 修复后的效果

重新采集数据后，TCP force数据将正确切分：

```python
tcp_root = zarr.open('demo_data/tcp_force/tcp_force_data.zarr', 'r')
episode_ends = tcp_root.attrs['episode_ends']
# 现在应该是: [<episode0_samples>, <episode0+1_samples>, ...]
```

每个episode的力数据可以独立提取：
```python
force = tcp_root['tcp_force'][:]
# Episode 0: force[0:episode_ends[0]]
# Episode 1: force[episode_ends[0]:episode_ends[1]]
```

## 测试验证

重新采集2个episodes后检查：
```bash
python -c "
import zarr
root = zarr.open('demo_data_new/tcp_force/tcp_force_data.zarr', 'r')
ends = root.attrs['episode_ends']
print('Episode ends:', ends)
print('Episodes数量:', len(ends))
for i, end in enumerate(ends):
    start = 0 if i == 0 else ends[i-1]
    print('Episode {}: {}个样本'.format(i, end - start))
"
```

## 兼容性

- 旧数据（demo_data_old）: `episode_ends = []`，可以作为单个长序列使用
- 新数据（demo_data_new）: `episode_ends` 正确记录，支持按episode切分

## 注意事项

1. TCP force采样率（60Hz）高于主观测频率（10Hz），所以每个episode的force样本数会是replay_buffer的约6倍
2. Episode切分点是在用户按 'S' 键时立即记录的，时间戳精确
3. 使用 `attrs` 而不是 `dataset` 存储 `episode_ends`，因为它是元数据
