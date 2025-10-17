#!/bin/bash
# 验证触觉视频存储修改

echo "=== 触觉视频存储验证脚本 ==="
echo ""

# 检查数据目录
if [ ! -d "demo_data_trian_2" ]; then
    echo "❌ demo_data_trian_2不存在"
    exit 1
fi

echo "📁 检查文件结构..."
echo ""

# 检查视频目录
echo "视频文件:"
find demo_data_trian_2/videos -name "*.mp4" | sort
echo ""

# 检查zarr数据
echo "📊 Zarr数据集:"
python3 << 'EOF'
import zarr
import sys

try:
    z = zarr.open('demo_data_trian_2/replay_buffer.zarr', 'r')
    data = z['data']
    
    print(f"Episode ends: {z.attrs.get('episode_ends', [])}")
    print(f"\nData keys:")
    for key in sorted(data.keys()):
        if hasattr(data[key], 'shape'):
            shape = data[key].shape
            dtype = data[key].dtype
            # Calculate size in MB
            size_bytes = data[key].nbytes
            size_mb = size_bytes / (1024 * 1024)
            
            marker = "❌" if "tactile_diff" in key else "✓"
            print(f"  {marker} {key:25s} shape={shape}, dtype={dtype}, size={size_mb:.2f}MB")
            
            # Check if tactile_diff still exists
            if "tactile_diff" in key:
                print(f"     ⚠️  WARNING: tactile_diff should be removed!")
                sys.exit(1)
    
    # Check if tactile_force exists
    if 'tactile_force_0' in data and 'tactile_force_1' in data:
        print(f"\n✓ tactile_force数据存在")
        print(f"  tactile_force_0: {data['tactile_force_0'].shape}")
        print(f"  tactile_force_1: {data['tactile_force_1'].shape}")
    else:
        print(f"\n⚠️  tactile_force数据缺失")
    
    print(f"\n✅ 所有检查通过！tactile_diff已移除，只保留tactile_force")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
EOF

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ 验证失败！"
    echo ""
    echo "建议操作:"
    echo "1. 删除旧数据: rm -rf demo_data_trian_2"
    echo "2. 重新录制测试数据: python my_real_robot_force.py -o demo_data_test --robot_ip 192.168.3.4 --frequency 10 --tcp_force_frequency 60"
    exit 1
fi

echo ""
echo "=== 存储空间对比 ==="
echo ""

# Calculate total size
total_size=$(du -sh demo_data_trian_2 | cut -f1)
zarr_size=$(du -sh demo_data_trian_2/replay_buffer.zarr | cut -f1)
video_size=$(du -sh demo_data_trian_2/videos | cut -f1)

echo "总大小:        $total_size"
echo "Zarr数据:      $zarr_size"
echo "视频数据:      $video_size"
echo ""

# Check if tactile videos exist
echo "🎥 检查触觉视频..."
tactile_count=$(find demo_data_trian_2/videos -name "tactile_*.mp4" | wc -l)
if [ $tactile_count -gt 0 ]; then
    echo "✅ 找到 $tactile_count 个触觉视频文件:"
    find demo_data_trian_2/videos -name "tactile_*.mp4" -exec ls -lh {} \; | awk '{print "  "$9" - "$5}'
else
    echo "⚠️  未找到触觉视频文件（可能使用旧版本录制）"
fi

echo ""
echo "=== 验证完成 ==="
