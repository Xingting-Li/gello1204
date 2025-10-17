#!/usr/bin/env python3
"""List all RealSense devices"""
import pyrealsense2 as rs

print("Listing all connected RealSense devices...")
print("=" * 60)

ctx = rs.context()
devices = ctx.query_devices()

print(f"Found {len(devices)} RealSense device(s):\n")

for i, dev in enumerate(devices):
    serial = dev.get_info(rs.camera_info.serial_number)
    name = dev.get_info(rs.camera_info.name)
    print(f"{i+1}. Serial: {serial}")
    print(f"   Name: {name}")
    print()
