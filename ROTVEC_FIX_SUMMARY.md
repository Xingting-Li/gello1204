# Rotvec万向锁修复总结

## 🎯 问题根源

Rotvec（轴角表示）在±π附近会发生跳变：
- 角度接近π时，rotvec ≈ [axis * π]
- 同一旋转可以表示为 [axis * θ] 或 [-axis * (2π-θ)]
- 当角度从π的一侧跨越到另一侧时，rotvec会突然从 +π 跳到 -π

**影响范围：**
- 观测数据 `robot_eef_pose`：训练时作为输入
- 动作数据 `action`：训练目标

## 🔧 完整修复方案

### 1️⃣ 观测数据修复（RTDEController）

**位置：** `rtde_interpolation_controller_force_1029.py` 第707-730行

**修复时机：** 125Hz后台循环，从UR机器人读取后立即修复

**代码逻辑：**
```python
# 在后台循环中
last_rotvec = None  # 初始化

while keep_running:
    # 读取状态
    state['ActualTCPPose'] = rtde_r.getActualTCPPose()
    
    # 修复rotvec连续性
    current_rotvec = state['ActualTCPPose'][3:6]
    if last_rotvec is not None:
        q_prev = R.from_rotvec(last_rotvec).as_quat()
        q_curr = R.from_rotvec(current_rotvec).as_quat()
        if np.dot(q_prev, q_curr) < 0:
            # 翻转四元数，转回rotvec
            current_rotvec = R.from_quat(-q_curr).as_rotvec()
            state['ActualTCPPose'][3:6] = current_rotvec
    last_rotvec = current_rotvec.copy()
    
    # 存储修正后的状态
    ring_buffer.put(state)
```

**优势：**
- 在数据源头修复
- 高频检查（125Hz）
- 所有下游代码自动受益

### 2️⃣ 动作数据修复（exec_joint_actions）

**位置：** `my_real_env_force.py` 第1155-1181行

**修复时机：** 在 `ur7e_fk()` 计算后，存储到 `action_accumulator` 之前

**代码逻辑：**
```python
# 计算FK
base_poses = np.array([ur7e_fk(j) for j in new_joints])

# 批次内连续性修复
if len(base_poses) > 1:
    rotvecs = base_poses[:, 3:6]
    for i in range(1, len(rotvecs)):
        q_prev = R.from_rotvec(rotvecs[i-1]).as_quat()
        q_curr = R.from_rotvec(rotvecs[i]).as_quat()
        if np.dot(q_prev, q_curr) < 0:
            rotvecs[i] = R.from_quat(-q_curr).as_rotvec()
    base_poses[:, 3:6] = rotvecs

# 跨批次连续性修复
if hasattr(self, '_last_action_rotvec') and self._last_action_rotvec is not None:
    q_prev = R.from_rotvec(self._last_action_rotvec).as_quat()
    q_curr = R.from_rotvec(base_poses[0, 3:6]).as_quat()
    if np.dot(q_prev, q_curr) < 0:
        # 翻转整个当前批次
        for i in range(len(base_poses)):
            q = R.from_rotvec(base_poses[i, 3:6]).as_quat()
            base_poses[i, 3:6] = R.from_quat(-q).as_rotvec()

# 保存最后一个action的rotvec
self._last_action_rotvec = base_poses[-1, 3:6].copy()
```

**关键点：**
- 批次内修复：确保同一次调用内的多个action连续
- 跨批次修复：确保多次调用之间连续
- 状态重置：每个episode开始时重置 `_last_action_rotvec`

## 📊 验证方法

### 测试命令：
```bash
python my_real_robot_force.py -o demo_data_test_40 --robot_ip 192.168.3.4 --frequency 10 --tcp_force_frequency 60
```

### 验证脚本：
```bash
python verify_gimbal_fix.py demo_data_test_40
```

### 预期结果：
- 观测数据：0个异常跳变（>2.0 rad）
- 动作数据：0个异常跳变（>2.0 rad）
- 终端输出：看到修正日志

### 调试输出：
```
[RTDEController] ✅ Iter X: Rotvec跳变已修正
  dot_product=-0.99990736
  before: [-2.10438310  2.32965245  0.04964968]
  after:  [ 2.08970876 -2.32183610 -0.07988414]

[exec_joint_actions] ✅ 修正action跨批次跳变
```

## 🎓 原理说明

### 四元数连续性检查

四元数 q 和 -q 表示相同的旋转，但：
- 从 q₁ 到 q₂ 的差异：|q₂ - q₁|
- 从 q₁ 到 -q₂ 的差异：|-q₂ - q₁|

**判断规则：**
- `dot(q₁, q₂) > 0` → 使用 q₂
- `dot(q₁, q₂) < 0` → 使用 -q₂

这样可以确保：
1. 相邻的四元数在同一半球
2. 转换回rotvec时保持连续性
3. 避免±π跳变

## ✅ 完成状态

- [x] 观测数据修复（RTDEController）
- [x] 动作数据修复（exec_joint_actions）
- [x] 状态变量重置（start_episode）
- [x] 调试日志（详细输出）
- [ ] 测试验证（demo_data_test_40）

## 📝 注意事项

1. **不要修改ur7e_fk()函数本身**
   - FK计算是确定性的，修改会破坏正确性
   - 在使用FK结果时修复连续性

2. **观测和动作都要修复**
   - 观测：policy的输入
   - 动作：policy的输出目标
   - 两者不一致会导致训练困难

3. **保持6D格式**
   - 不要改成quaternion（8D）
   - 保持 [x,y,z,rx,ry,rz] 格式
   - 只修复连续性，不改变表示方法
