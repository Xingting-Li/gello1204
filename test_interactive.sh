#!/bin/bash
# 测试交互式数据采集（无GUI版本）

echo "=========================================="
echo "Interactive Data Collection Test"
echo "=========================================="
echo "Controls:"
echo "  C - Start recording"
echo "  S - Stop recording"  
echo "  Q - Quit program"
echo "  Backspace - Delete last episode"
echo "  Space - Stage marker"
echo ""
echo "Note: No GUI window (headless mode)"
echo "Status will be printed every 5 seconds"
echo "=========================================="
echo ""

python my_real_robot_force.py \
    -o demo_data_interactive \
    --robot_ip 192.168.3.4 \
    --frequency 10 \
    --tcp_force_frequency 120
