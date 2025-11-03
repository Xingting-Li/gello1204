#!/usr/bin/env python3
"""
Fix robot_gripper shape from (N,) to (N, 1) in existing replay buffer
"""
import zarr
import numpy as np
import shutil
import os

def fix_gripper_shape(zarr_path):
    """Fix robot_gripper shape in replay buffer"""
    
    # Backup first
    backup_path = zarr_path + '.backup'
    if not os.path.exists(backup_path):
        print(f"Creating backup: {backup_path}")
        shutil.copytree(zarr_path, backup_path)
    
    # Open zarr in read-write mode
    store = zarr.DirectoryStore(zarr_path)
    root = zarr.open(store, mode='r+')
    
    # Check if robot_gripper exists
    if 'robot_gripper' not in root['data']:
        print("robot_gripper not found in data")
        return
    
    # Get current data
    gripper_data = root['data']['robot_gripper'][:]
    print(f"Current robot_gripper shape: {gripper_data.shape}")
    
    if len(gripper_data.shape) == 1:
        print("Reshaping from (N,) to (N, 1)")
        
        # Delete old array
        del root['data']['robot_gripper']
        
        # Create new array with correct shape
        new_shape = (gripper_data.shape[0], 1)
        new_data = gripper_data.reshape(new_shape)
        
        root['data'].create_dataset(
            'robot_gripper',
            data=new_data,
            shape=new_shape,
            chunks=(1, 1),
            dtype=gripper_data.dtype,
            overwrite=True
        )
        
        print(f"New robot_gripper shape: {root['data']['robot_gripper'].shape}")
        print("✓ Fixed!")
    else:
        print("Shape is already correct, no changes needed")
    
    # Delete cache files that need to be regenerated
    cache_pattern = zarr_path.replace('/replay_buffer.zarr', '/*.zarr.zip*')
    print(f"\nRemember to delete cache files: {cache_pattern}")

if __name__ == '__main__':
    zarr_path = 'demo_data_train/replay_buffer.zarr'
    fix_gripper_shape(zarr_path)
    
    # Verify
    print("\n=== Verification ===")
    rb = zarr.open(zarr_path, 'r')
    print(f"robot_gripper shape: {rb['data']['robot_gripper'].shape}")
    print(f"Sample data[0]: {rb['data']['robot_gripper'][0]}")
