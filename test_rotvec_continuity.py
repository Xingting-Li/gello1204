#!/usr/bin/env python3
"""
实时监控rotvec连续性测试

在采集数据时实时显示rotvec变化情况
"""
import numpy as np
import time

def test_rotvec_unwrap():
    """测试rotvec unwrap算法"""
    import scipy.spatial.transform as st
    
    print("🧪 测试rotvec连续性修复算法")
    print("="*60)
    
    # 创建一个会产生跳变的rotvec序列
    # 接近π的旋转
    angle1 = 3.0  # 接近π
    axis1 = np.array([1, 0, 0]) / np.linalg.norm([1, 0, 0])
    rotvec1 = axis1 * angle1
    
    # 稍微旋转后（应该很接近，但rotvec可能跳变）
    angle2 = 3.2
    axis2 = np.array([1.1, 0, 0]) / np.linalg.norm([1.1, 0, 0])
    rotvec2 = axis2 * angle2
    
    print(f"测试案例1: 接近π的连续旋转")
    print(f"  rotvec1: {rotvec1} (angle={angle1:.3f})")
    print(f"  rotvec2: {rotvec2} (angle={angle2:.3f})")
    print(f"  直接差异: {np.linalg.norm(rotvec2 - rotvec1):.3f}")
    
    # 测试四元数连续性检查
    q1 = st.Rotation.from_rotvec(rotvec1).as_quat()
    q2 = st.Rotation.from_rotvec(rotvec2).as_quat()
    
    print(f"\n四元数检查:")
    print(f"  q1: {q1}")
    print(f"  q2: {q2}")
    print(f"  点积: {np.dot(q1, q2):.3f}")
    
    if np.dot(q1, q2) < 0:
        print(f"  ❌ 检测到符号跳变，翻转q2")
        q2_fixed = -q2
        rotvec2_fixed = st.Rotation.from_quat(q2_fixed).as_rotvec()
        print(f"  修复后rotvec2: {rotvec2_fixed}")
        print(f"  修复后差异: {np.linalg.norm(rotvec2_fixed - rotvec1):.3f}")
    else:
        print(f"  ✅ 无需翻转")
    
    print("\n" + "="*60)
    print("✅ 算法测试完成\n")


def analyze_demo_data(data_dir):
    """分析demo数据中的rotvec连续性"""
    import zarr
    
    print(f"\n🔍 分析数据: {data_dir}")
    print("="*60)
    
    try:
        rb = zarr.open(f'{data_dir}/replay_buffer.zarr', 'r')
        eef_pose = rb['data']['robot_eef_pose'][:]
        
        if eef_pose.shape[1] != 6:
            print(f"❌ 数据不是6D格式: {eef_pose.shape}")
            return
        
        rotvecs = eef_pose[:, 3:6]
        
        # 计算每一步的变化
        diffs = np.diff(rotvecs, axis=0)
        diff_norms = np.linalg.norm(diffs, axis=1)
        
        print(f"📊 Rotvec变化统计:")
        print(f"  样本数: {len(rotvecs)}")
        print(f"  平均变化: {np.mean(diff_norms):.4f} rad")
        print(f"  中位数变化: {np.median(diff_norms):.4f} rad")
        print(f"  最大变化: {np.max(diff_norms):.4f} rad")
        print(f"  标准差: {np.std(diff_norms):.4f} rad")
        
        # 统计不同范围的变化
        small = np.sum(diff_norms < 0.1)
        medium = np.sum((diff_norms >= 0.1) & (diff_norms < 0.5))
        large = np.sum((diff_norms >= 0.5) & (diff_norms < 2.0))
        huge = np.sum(diff_norms >= 2.0)
        
        print(f"\n📈 变化分布:")
        print(f"  <0.1 rad (正常): {small} ({100*small/len(diff_norms):.1f}%)")
        print(f"  0.1-0.5 rad (中等): {medium} ({100*medium/len(diff_norms):.1f}%)")
        print(f"  0.5-2.0 rad (较大): {large} ({100*large/len(diff_norms):.1f}%)")
        print(f"  ≥2.0 rad (异常): {huge} ({100*huge/len(diff_norms):.1f}%)")
        
        if huge > 0:
            print(f"\n🚨 发现 {huge} 个异常跳变:")
            huge_indices = np.where(diff_norms >= 2.0)[0]
            for idx in huge_indices[:5]:
                print(f"  Step {idx}->{idx+1}:")
                print(f"    Before: {rotvecs[idx]}")
                print(f"    After:  {rotvecs[idx+1]}")
                print(f"    Diff:   {diffs[idx]} (norm={diff_norms[idx]:.3f})")
        else:
            print(f"\n✅ 没有检测到异常跳变 (≥2.0 rad)")
            
    except Exception as e:
        print(f"❌ 分析失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    import sys
    
    # 测试算法
    test_rotvec_unwrap()
    
    # 如果提供了数据目录，分析数据
    if len(sys.argv) > 1:
        for data_dir in sys.argv[1:]:
            analyze_demo_data(data_dir)
    else:
        print("💡 用法:")
        print("  python test_rotvec_continuity.py                    # 仅测试算法")
        print("  python test_rotvec_continuity.py demo_data_test_35  # 分析数据")
        print("  python test_rotvec_continuity.py demo_data_test_34 demo_data_test_35  # 对比")
