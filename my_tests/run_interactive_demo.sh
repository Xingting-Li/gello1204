#!/bin/bash
# 快速启动数据收集脚本（带120Hz TCP力记录）

# 配置
OUTPUT_DIR="demo_data_$(date +%Y%m%d_%H%M%S)"
ROBOT_IP="192.168.3.4"
FREQUENCY=10  # Hz

echo "=========================================="
echo "启动交互式数据收集"
echo "=========================================="
echo "输出目录: $OUTPUT_DIR"
echo "机器人IP: $ROBOT_IP"
echo "控制频率: ${FREQUENCY}Hz"
echo "TCP力记录: 120Hz (自动启用)"
echo "相机: 双D435 (134722070414, 215222077435)"
echo "=========================================="
echo ""
echo "操作说明:"
echo "  C - 开始录制 (Start Recording)"
echo "  S - 停止录制 (Stop Recording)"
echo "  Q - 退出程序 (Quit)"
echo "  Backspace - 删除上一个episode"
echo "  Space - 切换Stage标记"
echo ""
echo "传感器配置:"
echo "  ✓ 双D435相机 @ 30Hz"
echo "  ✓ 双触觉传感器 @ 30Hz"
echo "  ✓ 夹爪监控 @ 100Hz"
echo "  ✓ TCP力独立记录 @ 120Hz"
echo "  ✓ SmallArm伪控制"
echo "=========================================="
echo ""

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 运行数据收集
python my_real_robot_force.py \
    -o "$OUTPUT_DIR" \
    --robot_ip "$ROBOT_IP" \
    --frequency "$FREQUENCY" \
    --tcp_force_frequency 120 \
    --multi_camera_vis True

echo ""
echo "=========================================="
echo "数据收集完成！"
echo "=========================================="
echo "保存的数据:"
echo "  - 观测数据 (10Hz): ${OUTPUT_DIR}/replay_buffer.zarr"
echo "  - TCP力数据 (120Hz): ${OUTPUT_DIR}/tcp_force/tcp_force_data.zarr"
echo "  - 视频: ${OUTPUT_DIR}/videos/"
echo ""
echo "检查数据:"
echo "  python check_zarr_data.py ${OUTPUT_DIR}/replay_buffer.zarr"
echo "  python check_tcp_force_data.py ${OUTPUT_DIR}/tcp_force/tcp_force_data.zarr"
