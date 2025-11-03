#!/bin/bash

# GELLO控制UR机械臂快速启动脚本
# 使用方法: ./quick_start_gello.sh

# 设置颜色
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "========================================"
echo "GELLO控制UR机械臂 - 快速启动"
echo "========================================"
echo ""

# 默认参数
DEFAULT_ROBOT_IP="192.168.1.100"
DEFAULT_OUTPUT_DIR="./demo_data_$(date +%Y%m%d_%H%M%S)"
DEFAULT_FREQUENCY=10

# 读取参数或使用默认值
echo "请输入UR机械臂IP地址 [默认: $DEFAULT_ROBOT_IP]:"
read ROBOT_IP
ROBOT_IP=${ROBOT_IP:-$DEFAULT_ROBOT_IP}

echo "请输入输出目录 [默认: $DEFAULT_OUTPUT_DIR]:"
read OUTPUT_DIR
OUTPUT_DIR=${OUTPUT_DIR:-$DEFAULT_OUTPUT_DIR}

echo "请输入控制频率(Hz) [默认: $DEFAULT_FREQUENCY]:"
read FREQUENCY
FREQUENCY=${FREQUENCY:-$DEFAULT_FREQUENCY}

# 显示配置
echo ""
echo -e "${GREEN}配置信息:${NC}"
echo "  UR机械臂IP: $ROBOT_IP"
echo "  输出目录: $OUTPUT_DIR"
echo "  控制频率: ${FREQUENCY}Hz"
echo ""

# 检查GELLO设备
echo -e "${YELLOW}检查GELLO设备...${NC}"
TTYUSB_COUNT=$(ls /dev/ttyUSB* 2>/dev/null | wc -l)
SERIAL_COUNT=$(ls /dev/serial/by-id/ 2>/dev/null | wc -l)

if [ $TTYUSB_COUNT -gt 0 ]; then
    echo -e "${GREEN}✓ 检测到 $TTYUSB_COUNT 个 /dev/ttyUSB* 设备${NC}"
    ls /dev/ttyUSB* 2>/dev/null
    echo ""
    echo "建议使用专用启动脚本:"
    echo "  python start_gello_ttyusb.py -o \"$OUTPUT_DIR\" -ri $ROBOT_IP -f $FREQUENCY"
    echo ""
    echo "是否使用ttyUSB模式? (y/n)"
    read USE_TTYUSB
    if [ "$USE_TTYUSB" = "y" ]; then
        CMD="python start_gello_ttyusb.py -o \"$OUTPUT_DIR\" -ri $ROBOT_IP -f $FREQUENCY"
        echo -e "${GREEN}执行命令:${NC} $CMD"
        echo ""
        eval $CMD
        exit 0
    fi
elif [ $SERIAL_COUNT -gt 0 ]; then
    echo -e "${GREEN}✓ 检测到 $SERIAL_COUNT 个 /dev/serial/by-id/* 设备${NC}"
    ls /dev/serial/by-id/ 2>/dev/null
else
    echo -e "${RED}错误: 未检测到GELLO设备${NC}"
    echo "请检查:"
    echo "  1. GELLO设备是否已连接"
    echo "  2. USB权限: sudo usermod -a -G dialout $USER"
    echo "  3. 重新登录使权限生效"
    exit 1
fi

# 检查网络连接
echo ""
echo -e "${YELLOW}检查UR机械臂连接...${NC}"
if ping -c 1 -W 2 $ROBOT_IP > /dev/null 2>&1; then
    echo -e "${GREEN}✓ UR机械臂可访问${NC}"
else
    echo -e "${RED}警告: 无法ping通UR机械臂 ($ROBOT_IP)${NC}"
    echo "继续吗? (y/n)"
    read CONTINUE
    if [ "$CONTINUE" != "y" ]; then
        exit 1
    fi
fi

# 创建输出目录
echo ""
echo -e "${YELLOW}创建输出目录...${NC}"
mkdir -p "$OUTPUT_DIR"
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ 输出目录创建成功${NC}"
else
    echo -e "${RED}错误: 无法创建输出目录${NC}"
    exit 1
fi

# 激活conda环境（如果需要）
if [ -n "$CONDA_DEFAULT_ENV" ]; then
    echo -e "${GREEN}✓ Conda环境已激活: $CONDA_DEFAULT_ENV${NC}"
else
    echo -e "${YELLOW}提示: 没有激活conda环境${NC}"
    echo "是否需要激活? (y/n)"
    read ACTIVATE_CONDA
    if [ "$ACTIVATE_CONDA" = "y" ]; then
        echo "请输入conda环境名称 [默认: robodiff]:"
        read CONDA_ENV
        CONDA_ENV=${CONDA_ENV:-robodiff}
        source $(conda info --base)/etc/profile.d/conda.sh
        conda activate $CONDA_ENV
    fi
fi

# 显示启动信息
echo ""
echo "========================================"
echo -e "${GREEN}准备启动程序${NC}"
echo "========================================"
echo ""
echo "启动后的操作:"
echo "  1. 等待初始化完成"
echo "  2. 按键盘 '1' 开始GELLO控制"
echo "  3. 按键盘 'C' 开始录制"
echo "  4. 按键盘 'S' 停止录制"
echo "  5. 按键盘 'Q' 退出程序"
echo ""
echo "按Enter键启动..."
read

# 启动程序
CMD="python my_real_robot_force.py -o \"$OUTPUT_DIR\" -ri $ROBOT_IP -f $FREQUENCY"
echo -e "${GREEN}执行命令:${NC} $CMD"
echo ""

eval $CMD

# 程序结束后的清理
echo ""
echo "========================================"
echo "程序已退出"
echo "========================================"
echo ""
echo "录制的数据保存在: $OUTPUT_DIR"
echo ""
echo "查看数据:"
echo "  python check_data/check_zarr_data.py --zarr_path $OUTPUT_DIR/replay_buffer.zarr"
echo ""
