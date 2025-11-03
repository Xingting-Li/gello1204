#!/usr/bin/env python3
"""
交互式Episode数据可视化工具 - 网页版
使用Plotly生成交互式图表，在浏览器中查看所有传感器数据
"""
import sys
import zarr
import numpy as np
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import cv2
import base64
from io import BytesIO
from PIL import Image


def load_episode_data(data_dir, episode_idx):
    """加载指定episode的所有数据"""
    data_dir = Path(data_dir)
    
    # 加载replay buffer
    replay_path = data_dir / 'replay_buffer.zarr'
    if not replay_path.exists():
        raise FileNotFoundError(f"未找到 replay_buffer.zarr: {replay_path}")
    
    root = zarr.open(str(replay_path), 'r')
    episode_ends = root['meta']['episode_ends'][:]
    
    # 计算episode范围
    start = 0 if episode_idx == 0 else episode_ends[episode_idx - 1]
    end = episode_ends[episode_idx]
    
    print(f"\n加载 Episode {episode_idx}: 帧 {start}-{end} (共 {end-start} 帧)")
    
    # 读取所有数据
    data = {}
    for key in root['data'].keys():
        data[key] = root['data'][key][start:end]
        print(f"  - {key}: {data[key].shape}")
    
    # 加载TCP force高频数据
    tcp_force_path = data_dir / 'tcp_force_data.zarr'
    tcp_data = {}
    if tcp_force_path.exists():
        try:
            tcp_root = zarr.open(str(tcp_force_path), 'r')
            
            # 检查是否有tcp_force和timestamp组
            if 'tcp_force' in tcp_root and 'timestamp' in tcp_root:
                tcp_force_group = tcp_root['tcp_force']
                timestamp_group = tcp_root['timestamp']
                
                # 尝试多种episode键名格式（整数和浮点数）
                possible_keys = [
                    str(episode_idx),           # "0", "1"
                    f"{episode_idx:.1f}",       # "0.0", "1.0"
                    f"{float(episode_idx):.1f}" # 确保浮点格式
                ]
                
                episode_key = None
                for key in possible_keys:
                    if key in tcp_force_group and key in timestamp_group:
                        episode_key = key
                        break
                
                if episode_key:
                    tcp_data['tcp_force'] = tcp_force_group[episode_key][:]
                    tcp_data['timestamp'] = timestamp_group[episode_key][:]
                    print(f"  - TCP force (60Hz): {tcp_data['tcp_force'].shape}")
                    
                    # 计算并打印TCP力均值
                    tcp_force_mean = np.mean(tcp_data['tcp_force'], axis=0)
                    print(f"    TCP力均值: Fx={tcp_force_mean[0]:.3f}, Fy={tcp_force_mean[1]:.3f}, Fz={tcp_force_mean[2]:.3f}, "
                          f"Mx={tcp_force_mean[3]:.3f}, My={tcp_force_mean[4]:.3f}, Mz={tcp_force_mean[5]:.3f}")
                else:
                    print(f"  ⚠️  警告: TCP force数据中没有找到Episode {episode_idx}的数据")
                    print(f"    可用的Episode键: {list(tcp_force_group.keys())[:10]}")  # 只显示前10个
            # 向后兼容：检查旧格式（episode_ends属性）
            elif 'episode_ends' in tcp_root.attrs:
                tcp_episode_ends = tcp_root.attrs['episode_ends']
                # 检查是否有对应的episode数据
                if episode_idx < len(tcp_episode_ends):
                    tcp_start = 0 if episode_idx == 0 else tcp_episode_ends[episode_idx - 1]
                    tcp_end = tcp_episode_ends[episode_idx]
                    
                    tcp_data['tcp_force'] = tcp_root['tcp_force'][tcp_start:tcp_end]
                    tcp_data['timestamp'] = tcp_root['timestamp'][tcp_start:tcp_end]
                    print(f"  - TCP force (60Hz): {tcp_data['tcp_force'].shape}")
                    
                    # 计算并打印TCP力均值
                    tcp_force_mean = np.mean(tcp_data['tcp_force'], axis=0)
                    print(f"    TCP力均值: Fx={tcp_force_mean[0]:.3f}, Fy={tcp_force_mean[1]:.3f}, Fz={tcp_force_mean[2]:.3f}, "
                          f"Mx={tcp_force_mean[3]:.3f}, My={tcp_force_mean[4]:.3f}, Mz={tcp_force_mean[5]:.3f}")
                else:
                    print(f"  ⚠️  警告: TCP force数据中没有Episode {episode_idx}的数据")
            else:
                print(f"  ⚠️  警告: TCP force数据中没有找到Episode {episode_idx}的数据")
        except Exception as e:
            print(f"  ⚠️  警告: 无法打开TCP force数据文件: {e}")
    else:
        print(f"  ⚠️  警告: TCP force数据目录不存在")
    
    # 加载视频帧
    video_dir = data_dir / 'videos' / str(episode_idx)
    video_data = {}
    if video_dir.exists():
        for video_file in sorted(video_dir.glob('*.mp4')):
            video_name = video_file.stem
            video_data[video_name] = str(video_file)
            print(f"  - 视频: {video_name}")
    
    return data, tcp_data, video_data, start, end


def extract_video_frames(video_path, num_frames=10):
    """从视频中提取关键帧"""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        cap.release()
        return []
    
    # 均匀采样帧
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # 转换为RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
    
    cap.release()
    return frames


def frame_to_base64(frame):
    """将numpy数组转换为base64编码的图像"""
    img = Image.fromarray(frame)
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    img_str = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


def create_visualization(data, tcp_data, video_data, episode_idx):
    """创建交互式可视化图表"""
    
    # 计算时间轴基准 (使用10Hz数据的第一个时间戳作为基准)
    base_timestamp = data['timestamp'][0]
    
    # 计算时间轴 (10Hz) - 使用实际时间戳
    time_10hz = data['timestamp'] - base_timestamp
    
    # 创建子图布局
    # 布局: 6行 x 2列
    fig = make_subplots(
        rows=6, cols=2,
        subplot_titles=(
            '机器人关节角度 (Joint Angles)', '末端执行器位姿 (EEF Pose)',
            '夹爪开度 (Gripper Width)', 'TCP力/力矩 (10Hz - Force & Torque)',
            '触觉传感器0力向量', '触觉传感器1力向量',
            'TCP力高频 (60Hz) - Force', 'TCP力高频 (60Hz) - Torque',
            '动作命令 (Action)', '时间戳',
            '相机视频帧', '触觉视频帧'
        ),
        vertical_spacing=0.06,
        horizontal_spacing=0.1,
        specs=[
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "image"}, {"type": "image"}]
        ]
    )
    
    # 1. 机器人关节角度
    if 'robot_joint' in data:
        joint_data = data['robot_joint']
        for i in range(min(6, joint_data.shape[1])):
            fig.add_trace(
                go.Scatter(x=time_10hz, y=joint_data[:, i], 
                          name=f'Joint {i}', mode='lines'),
                row=1, col=1
            )
    
    # 2. 末端执行器位姿
    if 'robot_eef_pose' in data:
        eef_data = data['robot_eef_pose']
        # 位置 (x, y, z)
        for i, label in enumerate(['X', 'Y', 'Z']):
            fig.add_trace(
                go.Scatter(x=time_10hz, y=eef_data[:, i], 
                          name=f'Pos {label}', mode='lines'),
                row=1, col=2
            )
        # 旋转 (rx, ry, rz)
        for i, label in enumerate(['Rx', 'Ry', 'Rz']):
            fig.add_trace(
                go.Scatter(x=time_10hz, y=eef_data[:, i+3], 
                          name=f'Rot {label}', mode='lines', 
                          line=dict(dash='dash')),
                row=1, col=2
            )
    
    # 3. 夹爪开度
    if 'robot_gripper' in data:
        gripper_data = data['robot_gripper']
        # 如果是二维数组，压缩为一维
        if gripper_data.ndim > 1:
            gripper_data = gripper_data.squeeze()
        fig.add_trace(
            go.Scatter(x=time_10hz, y=gripper_data, 
                      name='Gripper Width', mode='lines',
                      line=dict(color='purple', width=2)),
            row=2, col=1
        )
    
    # 4. TCP力 (10Hz) - Force
    if 'robot_tcp_force' in data:
        tcp_10hz = data['robot_tcp_force']
        for i, label in enumerate(['Fx', 'Fy', 'Fz']):
            fig.add_trace(
                go.Scatter(x=time_10hz, y=tcp_10hz[:, i], 
                          name=f'10Hz_{label}', mode='lines'),
                row=2, col=2
            )
        # 力矩 (Mx, My, Mz)
        for i, label in enumerate(['Mx', 'My', 'Mz']):
            fig.add_trace(
                go.Scatter(x=time_10hz, y=tcp_10hz[:, i+3], 
                          name=f'10Hz_{label}', mode='lines',
                          line=dict(dash='dash')),
                row=2, col=2
            )
    
    # 5. 触觉传感器0力向量
    if 'tactile_force_0' in data:
        tactile_0 = data['tactile_force_0']
        for i, label in enumerate(['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']):
            fig.add_trace(
                go.Scatter(x=time_10hz, y=tactile_0[:, i], 
                          name=f'T0_{label}', mode='lines'),
                row=3, col=1
            )
    
    # 6. 触觉传感器1力向量
    if 'tactile_force_1' in data:
        tactile_1 = data['tactile_force_1']
        for i, label in enumerate(['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']):
            fig.add_trace(
                go.Scatter(x=time_10hz, y=tactile_1[:, i], 
                          name=f'T1_{label}', mode='lines'),
                row=3, col=2
            )
    
    # 7 & 8. TCP力高频 (60Hz) - Force & Torque
    if 'tcp_force' in tcp_data and 'timestamp' in tcp_data:
        tcp_force = tcp_data['tcp_force']
        tcp_time = tcp_data['timestamp']
        # 使用与10Hz数据相同的基准时间，确保时间轴对齐
        tcp_time_rel = tcp_time - base_timestamp
        
        # Force (Fx, Fy, Fz)
        for i, label in enumerate(['Fx', 'Fy', 'Fz']):
            fig.add_trace(
                go.Scatter(x=tcp_time_rel, y=tcp_force[:, i], 
                          name=f'60Hz_{label}', mode='lines'),
                row=4, col=1
            )
        
        # Torque (Mx, My, Mz)
        for i, label in enumerate(['Mx', 'My', 'Mz']):
            fig.add_trace(
                go.Scatter(x=tcp_time_rel, y=tcp_force[:, i+3], 
                          name=f'60Hz_{label}', mode='lines'),
                row=4, col=2
            )
    else:
        # 如果没有60Hz数据，添加提示文本
        fig.add_annotation(
            text="⚠️ 未找到60Hz TCP力数据",
            xref="x7", yref="y7",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="red"),
            row=4, col=1
        )
        fig.add_annotation(
            text="⚠️ 未找到60Hz TCP力数据",
            xref="x8", yref="y8",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="red"),
            row=4, col=2
        )
    
    # 9. 动作命令
    if 'action' in data:
        action_data = data['action']
        for i in range(min(7, action_data.shape[1])):
            label = f'Act {i}' if i < 6 else 'Gripper'
            fig.add_trace(
                go.Scatter(x=time_10hz, y=action_data[:, i], 
                          name=label, mode='lines'),
                row=5, col=1
            )
    
    # 10. 时间戳差分 (检查同步)
    if 'timestamp' in data:
        timestamp = data['timestamp']
        dt = np.diff(timestamp)
        fig.add_trace(
            go.Scatter(x=time_10hz[1:], y=dt * 1000, 
                      name='dt (ms)', mode='lines',
                      line=dict(color='red')),
            row=5, col=2
        )
        # 添加理想值参考线
        fig.add_hline(y=100, line_dash="dash", line_color="green", 
                     annotation_text="理想100ms", row=5, col=2)
    
    # 11 & 12. 视频信息显示
    # 相机视频
    camera_videos = [k for k in video_data.keys() if 'tactile' not in k]
    if camera_videos:
        camera_text = "📹 相机视频:<br>" + "<br>".join([f"  • {v}" for v in camera_videos])
        camera_text += f"<br><br>视频文件位置:<br>{', '.join([Path(video_data[k]).name for k in camera_videos])}"
    else:
        camera_text = "⚠️ 未找到相机视频"
    
    fig.add_annotation(
        text=camera_text,
        xref="x11", yref="y11",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=12),
        align="left",
        row=6, col=1
    )
    
    # 触觉视频
    tactile_videos = [k for k in video_data.keys() if 'tactile' in k]
    if tactile_videos:
        tactile_text = "🤚 触觉视频:<br>" + "<br>".join([f"  • {v}" for v in tactile_videos])
        tactile_text += f"<br><br>视频文件位置:<br>{', '.join([Path(video_data[k]).name for k in tactile_videos])}"
    else:
        tactile_text = "⚠️ 未找到触觉视频"
    
    fig.add_annotation(
        text=tactile_text,
        xref="x12", yref="y12",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=12),
        align="left",
        row=6, col=2
    )
    
    # 更新布局
    fig.update_layout(
        height=2400,
        title_text=f"Episode {episode_idx} 数据可视化",
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    # 更新x轴标签
    for i in range(1, 6):
        fig.update_xaxes(title_text="Time (s)", row=i, col=1)
        fig.update_xaxes(title_text="Time (s)", row=i, col=2)
    
    return fig


def create_html_with_videos(plotly_html, video_data, episode_idx, data_dir):
    """创建包含视频播放器的完整HTML页面"""
    
    # 读取Plotly生成的HTML
    with open(plotly_html, 'r', encoding='utf-8') as f:
        html_content = f.read()
    
    # 创建视频部分的HTML
    video_html = """
    <div style="margin: 20px; padding: 20px; background-color: #f5f5f5; border-radius: 10px;">
        <h2 style="text-align: center; color: #333;">📹 Episode {episode_idx} 视频回放</h2>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 20px;">
""".format(episode_idx=episode_idx)
    
    # 分类视频
    camera_videos = [(k, v) for k, v in video_data.items() if 'tactile' not in k]
    tactile_videos = [(k, v) for k, v in video_data.items() if 'tactile' in k]
    
    # 添加相机视频
    if camera_videos:
        video_html += """
            <div style="text-align: center;">
                <h3 style="color: #2196F3;">🎥 相机视频</h3>
"""
        for name, path in camera_videos:
            # 使用绝对路径确保浏览器能找到视频
            video_path = Path(data_dir).absolute() / 'videos' / str(episode_idx) / f"{name}.mp4"
            video_url = video_path.as_uri()  # 转换为 file:// URL
            video_html += f"""
                <div style="margin: 10px;">
                    <h4>相机 {name}</h4>
                    <video width="400" controls autoplay loop muted playsinline>
                        <source src="{video_url}" type="video/mp4">
                        您的浏览器不支持视频标签。
                    </video>
                </div>
"""
        video_html += """
            </div>
"""
    
    # 添加触觉视频
    if tactile_videos:
        video_html += """
            <div style="text-align: center;">
                <h3 style="color: #FF9800;">🤚 触觉传感器视频</h3>
"""
        for name, path in tactile_videos:
            # 使用绝对路径确保浏览器能找到视频
            video_path = Path(data_dir).absolute() / 'videos' / str(episode_idx) / f"{name}.mp4"
            video_url = video_path.as_uri()  # 转换为 file:// URL
            video_html += f"""
                <div style="margin: 10px;">
                    <h4>触觉传感器 {name.replace('tactile_', '')}</h4>
                    <video width="400" controls autoplay loop muted playsinline>
                        <source src="{video_url}" type="video/mp4">
                        您的浏览器不支持视频标签。
                    </video>
                </div>
"""
        video_html += """
            </div>
"""
    
    video_html += """
        </div>
        <p style="text-align: center; margin-top: 20px; color: #666;">
            💡 提示: 视频会自动循环播放。您可以使用控制栏来暂停、调整播放速度等。
        </p>
    </div>
"""
    
    # 在</body>标签之前插入视频HTML
    html_content = html_content.replace('</body>', video_html + '\n</body>')
    
    # 写回文件
    with open(plotly_html, 'w', encoding='utf-8') as f:
        f.write(html_content)


def main():
    if len(sys.argv) < 2:
        print("用法: python visualize_episode_web.py <数据目录>")
        print("示例: python visualize_episode_web.py demo_data_test_2")
        sys.exit(1)
    
    data_dir = sys.argv[1]
    
    # 检查数据目录
    if not Path(data_dir).exists():
        print(f"❌ 数据目录不存在: {data_dir}")
        sys.exit(1)
    
    # 读取episode信息
    replay_path = Path(data_dir) / 'replay_buffer.zarr'
    if not replay_path.exists():
        print(f"❌ 未找到 replay_buffer.zarr")
        sys.exit(1)
    
    root = zarr.open(str(replay_path), 'r')
    episode_ends = root['meta']['episode_ends'][:]
    num_episodes = len(episode_ends)
    
    print("=" * 60)
    print(f"📦 数据目录: {data_dir}")
    print(f"📊 找到 {num_episodes} 个 Episode:")
    
    for i in range(num_episodes):
        start = 0 if i == 0 else episode_ends[i - 1]
        end = episode_ends[i]
        duration = (end - start) / 10.0
        print(f"  Episode {i}: {end - start} 帧 ({duration:.1f}秒)")
    
    print("=" * 60)
    
    # 让用户选择episode
    while True:
        try:
            choice = input(f"\n请选择要可视化的Episode (0-{num_episodes-1}), 或输入 'q' 退出: ")
            
            if choice.lower() == 'q':
                print("退出程序")
                break
            
            episode_idx = int(choice)
            
            if episode_idx < 0 or episode_idx >= num_episodes:
                print(f"❌ 无效的Episode索引，请输入 0-{num_episodes-1}")
                continue
            
            # 加载数据
            print(f"\n正在加载 Episode {episode_idx}...")
            data, tcp_data, video_data, start, end = load_episode_data(data_dir, episode_idx)
            
            # 创建可视化
            print("正在生成可视化图表...")
            fig = create_visualization(data, tcp_data, video_data, episode_idx)
            
            # 保存HTML文件
            output_file = f"episode_{episode_idx}_visualization.html"
            fig.write_html(output_file)
            
            # 添加视频播放器到HTML
            if video_data:
                print("正在添加视频播放器...")
                create_html_with_videos(output_file, video_data, episode_idx, data_dir)
            
            print(f"\n✅ 可视化完成!")
            print(f"📄 HTML文件已保存: {output_file}")
            print(f"🌐 在浏览器中打开该文件即可查看交互式图表")
            if video_data:
                print(f"📹 包含 {len(video_data)} 个视频播放器（自动播放）")
            
            # 尝试在浏览器中打开
            import webbrowser
            try:
                webbrowser.open(f'file://{Path(output_file).absolute()}')
                print("🚀 已在浏览器中打开")
            except:
                print("⚠️  无法自动打开浏览器，请手动打开HTML文件")
            
        except ValueError:
            print("❌ 请输入有效的数字")
        except KeyboardInterrupt:
            print("\n\n程序被中断")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    main()
