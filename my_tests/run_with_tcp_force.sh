#!/bin/bash
# Script to run data collection with 120Hz TCP force logging enabled (independent thread)

# Configuration
OUTPUT_DIR="data_collection_$(date +%Y%m%d_%H%M%S)"
ROBOT_IP="192.168.3.4"
DURATION=5  # seconds
FREQUENCY=10  # Hz

echo "=========================================="
echo "Data Collection with 120Hz TCP Force Log"
echo "=========================================="
echo "Output directory: $OUTPUT_DIR"
echo "Robot IP: $ROBOT_IP"
echo "Duration: ${DURATION}s"
echo "Control frequency: ${FREQUENCY}Hz"
echo "TCP force log: 120Hz (independent thread)"
echo "=========================================="
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run the data collection
python my_real_robot_force_headless.py \
    -o "$OUTPUT_DIR" \
    --robot_ip "$ROBOT_IP" \
    --duration "$DURATION" \
    --frequency "$FREQUENCY" \
    --tcp_force_log_dir "${OUTPUT_DIR}/tcp_force"

echo ""
echo "=========================================="
echo "Data collection completed!"
echo "=========================================="
echo "Saved data:"
echo "  - Replay buffer (10Hz): ${OUTPUT_DIR}/replay_buffer.zarr"
echo "  - TCP force (120Hz): ${OUTPUT_DIR}/tcp_force/tcp_force_data.zarr"
echo "  - Videos: ${OUTPUT_DIR}/videos/"
echo ""
echo "To check the data:"
echo "  python check_zarr_data.py ${OUTPUT_DIR}/replay_buffer.zarr"
echo "  python check_tcp_force_data.py ${OUTPUT_DIR}/tcp_force/tcp_force_data.zarr"
