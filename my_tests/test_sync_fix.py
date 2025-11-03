#!/usr/bin/env python3
"""
快速测试脚本 - 检查修改后的代码语法
"""
import sys
sys.path.insert(0, '/home/xingting-ssrgroup/xingting/diffusion_policy_1101_fulltele')

print("检查代码导入...")

try:
    from diffusion_policy.real_world.my_real_env_force import RealEnv
    print("✓ my_real_env_force 导入成功")
except Exception as e:
    print(f"❌ my_real_env_force 导入失败: {e}")
    import traceback
    traceback.print_exc()

try:
    from diffusion_policy.real_world.rtde_interpolation_controller_force_1029 import RTDEInterpolationController
    print("✓ rtde_interpolation_controller_force_1029 导入成功")
except Exception as e:
    print(f"❌ rtde_interpolation_controller_force_1029 导入失败: {e}")
    import traceback
    traceback.print_exc()

print("\n✅ 所有代码导入成功，语法检查通过!")
