#!/usr/bin/env python3
"""
Simple test script to verify multi-camera visualization
"""
import cv2
import numpy as np
from diffusion_policy.common.cv2_util import optimal_row_cols

def test_multi_camera_layout():
    """Test multi-camera grid layout calculation and rendering"""
    print("Testing multi-camera visualization layout...")

    # Simulate 2 cameras with 640x480 resolution
    n_cameras = 2
    frame_h, frame_w = 480, 640
    wh_ratio = frame_w / frame_h

    # Calculate optimal layout
    rw, rh, n_cols, n_rows = optimal_row_cols(
        n_cameras=n_cameras,
        in_wh_ratio=wh_ratio,
        max_resolution=(1280, 720)
    )

    print(f"Optimal layout for {n_cameras} cameras:")
    print(f"  Grid: {n_rows} rows x {n_cols} cols")
    print(f"  Cell size: {rw} x {rh}")
    print(f"  Total canvas: {rw * n_cols} x {rh * n_rows}")

    # Create test frames (simulate camera outputs)
    test_frames = []
    for i in range(n_cameras):
        # Create a frame with camera index displayed
        frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
        cv2.putText(frame, f'Camera {i}', (50, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        # Add some color coding
        if i == 0:
            frame[:, :, 0] = 100  # Blue tint for camera 0
        else:
            frame[:, :, 1] = 100  # Green tint for camera 1
        test_frames.append(frame)

    # Create grid canvas
    grid_h = rh * n_rows
    grid_w = rw * n_cols
    vis_img = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)

    # Place each camera in the grid
    for i in range(min(n_cameras, n_rows * n_cols)):
        row = i // n_cols
        col = i % n_cols

        # Resize camera frame to fit grid cell
        frame = test_frames[i]
        resized_frame = cv2.resize(frame, (rw, rh))

        # Place in grid
        y_start = row * rh
        y_end = y_start + rh
        x_start = col * rw
        x_end = x_start + rw
        vis_img[y_start:y_end, x_start:x_end] = resized_frame

    # Add grid lines for clarity
    for r in range(1, n_rows):
        y = r * rh
        cv2.line(vis_img, (0, y), (grid_w, y), (255, 255, 255), 2)
    for c in range(1, n_cols):
        x = c * rw
        cv2.line(vis_img, (x, 0), (x, grid_h), (255, 255, 255), 2)

    # Save test image
    cv2.imwrite('/home/xingting-ssrgroup/xingting/diffusion_policy/test_multi_camera_layout.png', vis_img)
    print("✓ Test layout image saved as test_multi_camera_layout.png")
    print("✓ Multi-camera visualization layout test passed!")

if __name__ == "__main__":
    test_multi_camera_layout()