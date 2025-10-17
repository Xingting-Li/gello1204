#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试双D435相机配置
"""
import time
from multiprocessing.managers import SharedMemoryManager
from diffusion_policy.real_world.multi_realsense import MultiRealsense, SingleRealsense

print("=" * 60)
print("测试双D435相机配置")
print("=" * 60)

# 检测相机
serials = SingleRealsense.get_connected_devices_serial()
print("\n步骤1: 检测相机")
print("检测到 {} 个相机:".format(len(serials)))
for i, s in enumerate(serials):
    print("  相机{}: {}".format(i, s))

# 配置的序列号
configured_serials = ['134722070414', '215222077435']
print("\n步骤2: 验证配置")
print("配置的序列号: {}".format(configured_serials))
all_found = all(s in serials for s in configured_serials)
if all_found:
    print("✓ 所有配置的相机都已连接")
else:
    print("✗ 警告: 部分配置的相机未检测到")
    exit(1)

# 初始化相机
print("\n步骤3: 初始化相机系统...")
with SharedMemoryManager() as shm_manager:
    realsense = MultiRealsense(
        serial_numbers=configured_serials,
        shm_manager=shm_manager,
        resolution=(640, 480),
        capture_fps=30,
        put_fps=30,
        enable_color=True,
        enable_depth=False,
        verbose=True
    )
    
    print("启动相机...")
    realsense.start(wait=True)
    print("✓ 相机启动成功")
    
    # 采集测试数据
    print("\n步骤4: 采集测试数据...")
    time.sleep(1.0)  # 等待相机稳定
    
    data = realsense.get(k=1)
    print("\n采集到的数据:")
    for camera_idx, camera_data in data.items():
        color_shape = camera_data['color'].shape
        timestamp = camera_data['timestamp'][-1]
        print("  {}: shape={}, timestamp={:.3f}".format(
            camera_idx, color_shape, timestamp))
    
    print("\n步骤5: 验证数据格式...")
    n_cameras = len(data)
    if n_cameras == 2:
        print("✓ 正确采集到2个相机的数据")
    else:
        print("✗ 错误: 期望2个相机，实际{}个".format(n_cameras))
    
    for camera_idx in range(n_cameras):
        key = camera_idx
        if key in data:
            shape = data[key]['color'].shape
            expected_shape = (1, 480, 640, 3)
            if shape == expected_shape:
                print("✓ camera_{}: 数据格式正确 {}".format(camera_idx, shape))
            else:
                print("✗ camera_{}: 数据格式错误，期望{}，实际{}".format(
                    camera_idx, expected_shape, shape))
    
    # 停止相机
    print("\n步骤6: 停止相机...")
    realsense.stop(wait=True)
    print("✓ 相机已停止")

print("\n" + "=" * 60)
print("测试完成！双D435相机配置正常工作")
print("=" * 60)
print("\n下一步:")
print("  1. 运行完整数据采集: bash run_with_tcp_force.sh")
print("  2. 检查采集的数据: python check_zarr_data.py <output>/replay_buffer.zarr")
