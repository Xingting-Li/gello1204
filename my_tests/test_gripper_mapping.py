#!/usr/bin/env python3
"""
测试夹爪映射
验证从GELLO的[0,1]到实际夹爪的[0,1000]的映射是否正确
"""

import numpy as np

def test_gripper_mapping():
    print("=" * 60)
    print("夹爪映射测试")
    print("=" * 60)
    
    # 测试用例
    test_cases = [
        (0.0, 0, "完全关闭"),
        (0.25, 250, "1/4开启"),
        (0.5, 500, "半开"),
        (0.75, 750, "3/4开启"),
        (1.0, 1000, "完全打开"),
        (-0.1, 0, "超出范围(负值) - 应该被限制到0"),
        (1.1, 1000, "超出范围(>1) - 应该被限制到1000"),
    ]
    
    print("\nGELLO归一化值 -> 实际夹爪指令")
    print("-" * 60)
    
    all_pass = True
    for gello_val, expected_gripper, description in test_cases:
        # 执行映射（与代码中相同的逻辑）
        gripper_pos = int(gello_val * 1000)
        gripper_pos = np.clip(gripper_pos, 0, 1000)
        
        # 检查结果
        passed = (gripper_pos == expected_gripper)
        status = "✓" if passed else "✗"
        
        print(f"{status} {gello_val:6.2f} -> {gripper_pos:4d} (期望: {expected_gripper:4d}) | {description}")
        
        if not passed:
            all_pass = False
    
    print("-" * 60)
    if all_pass:
        print("\n✓ 所有测试通过！")
    else:
        print("\n✗ 有测试失败")
    
    print("\n映射说明:")
    print("  GELLO端: 0.0 = 夹爪关闭, 1.0 = 夹爪打开")
    print("  实际夹爪: 0 = 关闭, 1000 = 打开")
    print("  映射公式: gripper_pos = clip(int(gello_val * 1000), 0, 1000)")
    print("=" * 60)

if __name__ == "__main__":
    test_gripper_mapping()
