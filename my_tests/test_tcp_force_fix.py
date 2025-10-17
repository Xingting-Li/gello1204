#!/usr/bin/env python3
"""
测试TCP force episode切分功能
"""
import os
import sys

# 检查文件修改
print("=" * 60)
print("检查代码修改")
print("=" * 60)

files_to_check = [
    ('diffusion_policy/real_world/rtde_interpolation_controller_force.py', 'tcp_force_episode_end_event'),
    ('diffusion_policy/real_world/my_real_env_force.py', 'Notifying robot controller')
]

for filepath, keyword in files_to_check:
    full_path = os.path.join(os.getcwd(), filepath)
    if os.path.exists(full_path):
        with open(full_path, 'r') as f:
            content = f.read()
            if keyword in content:
                print(f"✅ {filepath}: 包含 '{keyword}'")
            else:
                print(f"❌ {filepath}: 缺少 '{keyword}'")
    else:
        print(f"❌ {filepath}: 文件不存在")

print("\n" + "=" * 60)
print("使用说明")
print("=" * 60)
print("""
修改已完成，但需要重启程序才能生效！

请执行以下步骤：

1. 停止当前所有运行的 my_real_robot_force.py 进程
   pkill -9 -f "my_real_robot_force"

2. 重新采集数据
   python my_real_robot_force.py \\
       -o demo_data_final \\
       --robot_ip 192.168.3.4 \\
       --frequency 10 \\
       --tcp_force_frequency 60

3. 采集2个episodes后退出（按Q）

4. 验证episode切分
   python -c "
   import zarr
   root = zarr.open('demo_data_final/tcp_force/tcp_force_data.zarr', 'r')
   print('episode_ends:', root.attrs.get('episode_ends', []))
   "

预期结果：
   episode_ends: [<num1>, <num2>]  # 两个数字，不是空列表
""")
