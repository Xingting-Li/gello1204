#!/usr/bin/env python3
"""
可视化采集的数据 - 播放视频和触觉图像
"""
import sys
import zarr
import cv2
import numpy as np
from pathlib import Path
import time

def visualize_episode(data_dir, episode_id=0):
    """可视化指定episode的数据"""
    
    # 加载replay buffer
    zarr_path = Path(data_dir) / 'replay_buffer.zarr'
    if not zarr_path.exists():
        print("❌ 未找到 replay_buffer.zarr")
        return
    
    root = zarr.open(str(zarr_path), 'r')
    
    # 获取episode范围
    episode_ends = root['meta']['episode_ends'][:]
    if episode_id >= len(episode_ends):
        print("❌ Episode {} 不存在 (总共{}个episodes)".format(episode_id, len(episode_ends)))
        return
    
    start_idx = 0 if episode_id == 0 else episode_ends[episode_id - 1]
    end_idx = episode_ends[episode_id]
    
    print("="*60)
    print("播放 Episode {}".format(episode_id))
    print("="*60)
    print("帧范围: {} - {}".format(start_idx, end_idx))
    print("总帧数: {}".format(end_idx - start_idx))
    print("持续时间: {:.1f}秒 (10Hz)".format((end_idx - start_idx) / 10.0))
    print("\n按 'q' 退出, 'p' 暂停/继续, 空格键单步播放")
    print("="*60)
    
    # 加载数据
    robot_joint = root['data']['robot_joint'][start_idx:end_idx]
    robot_eef_pose = root['data']['robot_eef_pose'][start_idx:end_idx]
    robot_tcp_force = root['data']['robot_tcp_force'][start_idx:end_idx]
    tactile_diff_0 = root['data']['tactile_diff_0'][start_idx:end_idx]
    tactile_diff_1 = root['data']['tactile_diff_1'][start_idx:end_idx]
    tactile_force_0 = root['data']['tactile_force_0'][start_idx:end_idx]
    tactile_force_1 = root['data']['tactile_force_1'][start_idx:end_idx]
    timestamp = root['data']['timestamp'][start_idx:end_idx]
    
    # 播放循环
    frame_idx = 0
    paused = False
    single_step = False
    
    while frame_idx < len(robot_joint):
        # 创建显示图像
        # 触觉图像: 700x400 -> 缩小到350x200
        tac0 = cv2.resize(tactile_diff_0[frame_idx], (350, 200))
        tac1 = cv2.resize(tactile_diff_1[frame_idx], (350, 200))
        
        # 上下拼接两个触觉传感器
        tactile_vis = np.vstack([tac0, tac1])
        
        # 创建信息面板
        info_panel = np.zeros((400, 500, 3), dtype=np.uint8)
        
        # 写入信息
        y = 30
        cv2.putText(info_panel, "Episode: {}".format(episode_id), (10, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y += 30
        cv2.putText(info_panel, "Frame: {}/{}".format(frame_idx, len(robot_joint)), (10, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y += 30
        cv2.putText(info_panel, "Time: {:.2f}s".format((timestamp[frame_idx] - timestamp[0])), (10, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y += 40
        cv2.putText(info_panel, "Robot Joint (deg):", (10, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 1)
        for i in range(6):
            y += 25
            cv2.putText(info_panel, "  J{}: {:.1f}".format(i, np.rad2deg(robot_joint[frame_idx, i])), (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        y += 35
        cv2.putText(info_panel, "TCP Force (N/Nm):", (10, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 1)
        labels = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']
        for i in range(3):
            y += 25
            cv2.putText(info_panel, "  {}: {:.2f}".format(labels[i], robot_tcp_force[frame_idx, i]), (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # 拼接触觉和信息面板
        display = np.hstack([tactile_vis, info_panel])
        
        # 显示
        cv2.imshow('Episode Viewer', display)
        
        # 处理按键
        if paused or single_step:
            key = cv2.waitKey(0) & 0xFF
            single_step = False
        else:
            key = cv2.waitKey(100) & 0xFF  # 10Hz播放
        
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print("{'暂停' if paused else '继续播放'}")
        elif key == ord(' '):
            single_step = True
            frame_idx += 1
        elif not paused:
            frame_idx += 1
    
    cv2.destroyAllWindows()
    print("\n播放完成!")

def main():
    if len(sys.argv) < 2:
        print("用法: python visualize_collected_data.py <data_directory> [episode_id]")
        print("示例: python visualize_collected_data.py demo_data 0")
        sys.exit(1)
    
    data_dir = sys.argv[1]
    episode_id = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    
    visualize_episode(data_dir, episode_id)

if __name__ == '__main__':
    main()
