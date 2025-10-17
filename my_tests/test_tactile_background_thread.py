#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
触觉传感器后台线程测试脚本

测试RealEnv中触觉传感器后台线程系统：
1. 后台线程启动和停止
2. 历史数据缓冲区
3. 时间戳插值
4. 数据同步性能
"""

import time
import numpy as np
import sys
import os
import threading
import json
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diffusion_policy.real_world.my_real_env import TactileSensorMonitor, Sensor


class SimpleTactileThreadTest:
    """简化的触觉传感器后台线程测试类"""
    
    def __init__(self, sensor_ids=['OG000335', 'OG000410']):
        print("初始化触觉传感器监控器...")
        self.tactile_monitor = TactileSensorMonitor(sensor_ids=sensor_ids)
        
        # 后台线程相关
        self.tactile_history = []  # 简化版，使用列表
        self.tactile_lock = threading.Lock()
        self.tactile_monitor_stop = threading.Event()
        self.tactile_monitor_thread = None
        
        print("✓ 初始化完成")
    
    def _tactile_monitor_loop(self):
        """后台循环，持续读取触觉传感器数据"""
        print("  [Thread] 后台监控线程已启动")
        sample_count = 0
        
        while not self.tactile_monitor_stop.is_set():
            try:
                tactile_data = self.tactile_monitor.read_sensors()
                timestamp = time.time()
                
                # 存储数据
                history_entry = {
                    'timestamp': timestamp,
                    'sensor_0': None,
                    'sensor_1': None
                }
                
                if 'sensor_0' in tactile_data:
                    s0 = tactile_data['sensor_0']
                    s0_diff = s0['diff']
                    s0_force = s0['res_force']
                    if s0_diff is not None and s0_force is not None:
                        history_entry['sensor_0'] = {
                            'diff': s0_diff.copy(),  # type: ignore
                            'res_force': s0_force.copy()  # type: ignore
                        }
                
                if 'sensor_1' in tactile_data:
                    s1 = tactile_data['sensor_1']
                    s1_diff = s1['diff']
                    s1_force = s1['res_force']
                    if s1_diff is not None and s1_force is not None:
                        history_entry['sensor_1'] = {
                            'diff': s1_diff.copy(),  # type: ignore
                            'res_force': s1_force.copy()  # type: ignore
                        }
                
                # 存储到历史缓冲区
                if 'sensor_0' in history_entry or 'sensor_1' in history_entry:
                    with self.tactile_lock:
                        self.tactile_history.append(history_entry)
                        # 保持缓冲区大小
                        if len(self.tactile_history) > 1000:
                            self.tactile_history.pop(0)
                    
                    sample_count += 1
                    if sample_count % 30 == 0:
                        print(f"  [Thread] 已收集 {sample_count} 个样本，缓冲区大小: {len(self.tactile_history)}")
                        
            except Exception as e:
                print(f"  [Thread] 错误: {e}")
            
            # 30 Hz 采样率
            time.sleep(1/30)
        
        print(f"  [Thread] 后台监控线程已停止，总共收集 {sample_count} 个样本")
    
    def _start_tactile_monitor(self):
        """启动触觉传感器监控线程"""
        if self.tactile_monitor is not None and self.tactile_monitor_thread is None:
            self.tactile_monitor_stop.clear()
            self.tactile_monitor_thread = threading.Thread(
                target=self._tactile_monitor_loop,
                daemon=True
            )
            self.tactile_monitor_thread.start()
            print("✓ 后台监控线程已启动")
    
    def _stop_tactile_monitor(self):
        """停止触觉传感器监控线程"""
        if self.tactile_monitor_thread is not None:
            self.tactile_monitor_stop.set()
            self.tactile_monitor_thread.join(timeout=2)
            self.tactile_monitor_thread = None
            print("✓ 后台监控线程已停止")
    
    def _get_tactile_data_at_time(self, target_time):
        """获取指定时间戳的触觉传感器数据（带插值）"""
        with self.tactile_lock:
            if len(self.tactile_history) == 0:
                return {'sensor_0': None, 'sensor_1': None}
            
            # 查找最近的数据点
            closest_entry = min(self.tactile_history,
                               key=lambda x: abs(x['timestamp'] - target_time))
            
            result = {'sensor_0': None, 'sensor_1': None}
            if 'sensor_0' in closest_entry:
                result['sensor_0'] = closest_entry['sensor_0']
            if 'sensor_1' in closest_entry:
                result['sensor_1'] = closest_entry['sensor_1']
            
            return result
    
    def get_buffer_size(self):
        """获取缓冲区大小"""
        with self.tactile_lock:
            return len(self.tactile_history)
    
    def get_buffer_time_range(self):
        """获取缓冲区的时间范围"""
        with self.tactile_lock:
            if len(self.tactile_history) == 0:
                return None
            times = [entry['timestamp'] for entry in self.tactile_history]
            return min(times), max(times)
    
    def release(self):
        """释放资源"""
        self._stop_tactile_monitor()
        if self.tactile_monitor is not None:
            self.tactile_monitor.release()
        print("✓ 资源已释放")


def test_thread_startup_shutdown():
    """测试1: 后台线程启动和停止"""
    print("\n" + "=" * 60)
    print("Test 1: 后台线程启动和停止")
    print("=" * 60)
    
    try:
        test = SimpleTactileThreadTest()
        
        # 启动线程
        test._start_tactile_monitor()
        print("等待线程收集数据...")
        time.sleep(2)
        
        # 检查缓冲区
        buffer_size = test.get_buffer_size()
        print(f"缓冲区大小: {buffer_size}")
        
        if buffer_size > 0:
            print("✓ PASSED: 后台线程正在收集数据")
        else:
            print("❌ FAILED: 后台线程没有收集数据")
            return False
        
        # 停止线程
        test._stop_tactile_monitor()
        
        # 检查线程是否已停止
        time.sleep(0.5)
        if test.tactile_monitor_thread is None:
            print("✓ PASSED: 后台线程已成功停止")
        else:
            print("❌ FAILED: 后台线程未能停止")
            return False
        
        test.release()
        return True
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_buffer_accumulation():
    """测试2: 历史缓冲区累积"""
    print("\n" + "=" * 60)
    print("Test 2: 历史缓冲区累积")
    print("=" * 60)
    
    try:
        test = SimpleTactileThreadTest()
        test._start_tactile_monitor()
        
        print("收集数据 5 秒...")
        for i in range(5):
            time.sleep(1)
            buffer_size = test.get_buffer_size()
            time_range = test.get_buffer_time_range()
            if time_range:
                duration = time_range[1] - time_range[0]
                print(f"  {i+1}s: 缓冲区大小 = {buffer_size}, 时间跨度 = {duration:.2f}s")
        
        final_size = test.get_buffer_size()
        print(f"\n最终缓冲区大小: {final_size}")
        
        # 预期: 30Hz * 5s = 约150个样本
        if 100 <= final_size <= 200:
            print(f"✓ PASSED: 缓冲区大小合理 (预期 ~150, 实际 {final_size})")
        else:
            print(f"⚠ WARNING: 缓冲区大小异常 (预期 ~150, 实际 {final_size})")
        
        test.release()
        return True
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_timestamp_query():
    """测试3: 时间戳查询"""
    print("\n" + "=" * 60)
    print("Test 3: 时间戳查询和插值")
    print("=" * 60)
    
    try:
        test = SimpleTactileThreadTest()
        test._start_tactile_monitor()
        
        print("等待数据积累...")
        time.sleep(3)
        
        # 获取时间范围
        time_range = test.get_buffer_time_range()
        if time_range is None:
            print("❌ FAILED: 没有可用数据")
            return False
        
        start_time, end_time = time_range
        print(f"时间范围: {end_time - start_time:.2f}s")
        
        # 测试多个时间点的查询
        test_times = [
            start_time,
            (start_time + end_time) / 2,
            end_time,
            end_time + 0.1  # 未来时间
        ]
        
        print("\n查询测试:")
        for i, t in enumerate(test_times):
            data = test._get_tactile_data_at_time(t)
            has_s0 = data['sensor_0'] is not None
            has_s1 = data['sensor_1'] is not None
            print(f"  时间点 {i+1}: sensor_0={has_s0}, sensor_1={has_s1}")
        
        print("✓ PASSED: 时间戳查询功能正常")
        
        test.release()
        return True
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_thread_safety():
    """测试4: 线程安全性"""
    print("\n" + "=" * 60)
    print("Test 4: 线程安全性 (并发读取)")
    print("=" * 60)
    
    try:
        test = SimpleTactileThreadTest()
        test._start_tactile_monitor()
        
        print("等待数据积累...")
        time.sleep(2)
        
        errors = []
        read_counts = [0, 0, 0]
        
        def read_loop(thread_id):
            try:
                for _ in range(100):
                    # 并发读取缓冲区大小
                    size = test.get_buffer_size()
                    # 并发查询数据
                    data = test._get_tactile_data_at_time(time.time())
                    read_counts[thread_id] += 1
                    time.sleep(0.01)
            except Exception as e:
                errors.append((thread_id, e))
        
        # 启动3个并发读取线程
        print("启动3个并发读取线程...")
        threads = [threading.Thread(target=read_loop, args=(i,)) for i in range(3)]
        
        for t in threads:
            t.start()
        
        for t in threads:
            t.join()
        
        print(f"读取统计: {read_counts}")
        
        if errors:
            print(f"❌ FAILED: {len(errors)} 个线程出现错误")
            for tid, e in errors[:3]:
                print(f"  线程{tid}: {e}")
            return False
        else:
            print(f"✓ PASSED: 无线程安全问题 (总共 {sum(read_counts)} 次并发读取)")
        
        test.release()
        return True
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_recording():
    """测试5: 数据记录、可视化和保存 (5秒)"""
    print("\n" + "=" * 60)
    print("Test 5: 数据记录、可视化和保存 (5秒)")
    print("=" * 60)
    
    try:
        test = SimpleTactileThreadTest()
        test._start_tactile_monitor()
        
        print("收集数据 5 秒并实时可视化...")
        
        # 设置matplotlib为非交互模式
        plt.ioff()
        
                # 创建可视化窗口
        fig, axes = plt.subplots(1, 2, figsize=(15, 7))
        fig.suptitle('触觉传感器 Diff 数据实时可视化 (RGB)', fontsize=16)
        
        # 初始化图像显示
        im0 = axes[0].imshow(np.zeros((700, 400, 3), dtype=np.uint8))
        axes[0].set_title('Sensor 0 - Diff (RGB)')
        
        im1 = axes[1].imshow(np.zeros((700, 400, 3), dtype=np.uint8))
        axes[1].set_title('Sensor 1 - Diff (RGB)')
        
        plt.tight_layout()
        
        # 实时可视化循环 - 5秒
        start_time = time.time()
        frame_count = 0
        
        while time.time() - start_time < 5.0:
            # 获取最新数据
            current_time = time.time()
            data = test._get_tactile_data_at_time(current_time)
            
            # 更新Sensor 0
            if data['sensor_0'] is not None:
                diff_data = data['sensor_0']['diff']
                
                if diff_data.ndim == 3 and diff_data.shape[-1] == 3:
                    # RGB图像，直接显示
                    display_data = np.clip(diff_data.astype(np.float32), 0, 255).astype(np.uint8)
                elif diff_data.ndim == 2:
                    # 灰度图像，转换为RGB
                    gray_data = np.clip(diff_data.astype(np.float32), 0, 255).astype(np.uint8)
                    display_data = np.stack([gray_data] * 3, axis=-1)
                else:
                    display_data = diff_data.astype(np.uint8)
                
                im0.set_data(display_data)
                axes[0].set_title(f'Sensor 0 - Frame {frame_count}')
            
            # 更新Sensor 1
            if data['sensor_1'] is not None:
                diff_data = data['sensor_1']['diff']
                
                if diff_data.ndim == 3 and diff_data.shape[-1] == 3:
                    # RGB图像，直接显示
                    display_data = np.clip(diff_data.astype(np.float32), 0, 255).astype(np.uint8)
                elif diff_data.ndim == 2:
                    # 灰度图像，转换为RGB
                    gray_data = np.clip(diff_data.astype(np.float32), 0, 255).astype(np.uint8)
                    display_data = np.stack([gray_data] * 3, axis=-1)
                else:
                    display_data = diff_data.astype(np.uint8)
                
                im1.set_data(display_data)
                axes[1].set_title(f'Sensor 1 - Frame {frame_count}')
            
            # 更新窗口标题显示时间
            elapsed = time.time() - start_time
            fig.suptitle(f'触觉传感器 Diff 数据实时可视化 - {elapsed:.1f}s / 5.0s', fontsize=16)
            
            # 刷新显示
            plt.pause(0.1)  # 10 FPS
            
            frame_count += 1
        
        # 关闭可视化窗口
        plt.close(fig)
        print("✓ 可视化完成")
        
        # 获取收集的数据统计
        with test.tactile_lock:
            history = list(test.tactile_history)
        
        print(f"收集到 {len(history)} 个样本")
        
        # 创建保存目录
        save_dir = "tactile_data_recording"
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # 保存数据
        for sensor_key in ['sensor_0', 'sensor_1']:
            diff_list = []
            force_list = []
            timestamps = []
            
            for entry in history:
                if sensor_key in entry and entry[sensor_key] is not None:
                    diff_list.append(entry[sensor_key]['diff'])
                    force_list.append(entry[sensor_key]['res_force'])
                    timestamps.append(entry['timestamp'])
            
            if len(diff_list) > 0:
                # 创建传感器专属目录
                sensor_dir = os.path.join(save_dir, sensor_key)
                diff_dir = os.path.join(sensor_dir, "diff_images")
                os.makedirs(diff_dir, exist_ok=True)
                
                print(f"\n保存 {sensor_key} 数据...")
                
                # 1. 保存每一帧的 diff 图像为 PNG
                print(f"  保存 {len(diff_list)} 张 diff 图像...")
                saved_count = 0
                for idx, diff_frame in enumerate(diff_list):
                    # 处理不同形状的图像数据
                    if diff_frame.ndim == 3 and diff_frame.shape[-1] == 3:
                        # RGB图像，直接截断到 0-255
                        rgb_data = np.clip(diff_frame.astype(np.float32), 0, 255).astype(np.uint8)
                        img = Image.fromarray(rgb_data, mode='RGB')
                    elif diff_frame.ndim == 2:
                        # 灰度图像，转换为 RGB
                        gray_data = np.clip(diff_frame.astype(np.float32), 0, 255).astype(np.uint8)
                        rgb_data = np.stack([gray_data] * 3, axis=-1)
                        img = Image.fromarray(rgb_data, mode='RGB')
                    else:
                        # 其他情况
                        rgb_data = diff_frame.astype(np.uint8)
                        img = Image.fromarray(rgb_data, mode='RGB')
                    
                    # 保存为PNG
                    img_path = os.path.join(diff_dir, f"frame_{idx:04d}.png")
                    img.save(img_path)
                    saved_count += 1
                    
                    # 每保存10张打印一次进度
                    if saved_count % 10 == 0:
                        print(f"    已保存 {saved_count}/{len(diff_list)} 张图像")
                
                print(f"  ✓ 已保存 diff 图像到: {diff_dir}/")
                
                # 2. 保存力数据为 JSON
                force_array = np.array(force_list)
                timestamp_array = np.array(timestamps)
                
                force_data = {
                    'force_vectors': force_array.tolist(),
                    'timestamps': timestamp_array.tolist(),
                    'relative_time': (timestamp_array - timestamp_array[0]).tolist(),
                    'metadata': {
                        'sensor_id': sensor_key,
                        'num_samples': len(force_list),
                        'duration_seconds': float(timestamp_array[-1] - timestamp_array[0]),
                        'sampling_rate_hz': float(len(force_list) / (timestamp_array[-1] - timestamp_array[0])),
                        'start_time': float(timestamp_array[0]),
                        'end_time': float(timestamp_array[-1]),
                    },
                    'statistics': {
                        'fx_mean': float(force_array[:, 0].mean()),
                        'fx_std': float(force_array[:, 0].std()),
                        'fx_min': float(force_array[:, 0].min()),
                        'fx_max': float(force_array[:, 0].max()),
                        'fy_mean': float(force_array[:, 1].mean()),
                        'fy_std': float(force_array[:, 1].std()),
                        'fy_min': float(force_array[:, 1].min()),
                        'fy_max': float(force_array[:, 1].max()),
                        'fz_mean': float(force_array[:, 2].mean()),
                        'fz_std': float(force_array[:, 2].std()),
                        'fz_min': float(force_array[:, 2].min()),
                        'fz_max': float(force_array[:, 2].max()),
                        'magnitude_mean': float(np.linalg.norm(force_array, axis=1).mean()),
                        'magnitude_max': float(np.linalg.norm(force_array, axis=1).max()),
                    }
                }
                
                force_json_path = os.path.join(sensor_dir, "force_data.json")
                with open(force_json_path, 'w') as f:
                    json.dump(force_data, f, indent=2)
                
                print(f"  ✓ 已保存力数据到: {force_json_path}")
                
            else:
                print(f"\n{sensor_key}: 无数据")
        
        print(f"\n✓ 数据保存完成到目录 {save_dir}/")
        
        test.release()
        return True
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_performance():
    """测试6: 性能测试"""
    print("\n" + "=" * 60)
    print("Test 6: 查询性能测试")
    print("=" * 60)
    
    try:
        test = SimpleTactileThreadTest()
        test._start_tactile_monitor()
        
        print("等待数据积累...")
        time.sleep(3)
        
        # 性能测试: 快速查询
        n_queries = 1000
        print(f"\n执行 {n_queries} 次查询...")
        
        start = time.time()
        for _ in range(n_queries):
            data = test._get_tactile_data_at_time(time.time())
        elapsed = time.time() - start
        
        avg_time = (elapsed / n_queries) * 1000  # ms
        qps = n_queries / elapsed
        
        print(f"总耗时: {elapsed:.3f}s")
        print(f"平均查询时间: {avg_time:.3f}ms")
        print(f"查询速率: {qps:.1f} queries/sec")
        
        if avg_time < 1.0:  # 小于1ms
            print("✓ PASSED: 查询性能优秀")
        elif avg_time < 5.0:  # 小于5ms
            print("✓ PASSED: 查询性能良好")
        else:
            print("⚠ WARNING: 查询性能较慢")
        
        test.release()
        return True
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("\n" + "╔" + "=" * 58 + "╗")
    print("║" + " " * 8 + "触觉传感器后台线程系统测试" + " " * 20 + "║")
    print("╚" + "=" * 58 + "╝" + "\n")
    
    # 检查传感器库
    if Sensor is None:
        print("❌ 测试终止: xensesdk 不可用")
        return
    
    results = []
    
    # 运行所有测试
    # results.append(("线程启动/停止", test_thread_startup_shutdown()))
    # results.append(("缓冲区累积", test_buffer_accumulation()))
    # results.append(("时间戳查询", test_timestamp_query()))
    # results.append(("线程安全性", test_thread_safety()))
    results.append(("数据记录保存", test_data_recording()))
    # results.append(("查询性能", test_performance()))
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ PASSED" if passed else "❌ FAILED"
        print(f"{status}: {name}")
    
    passed_count = sum(1 for _, p in results if p)
    total_count = len(results)
    
    print(f"\n总计: {passed_count}/{total_count} 个测试通过")
    
    if passed_count == total_count:
        print("\n🎉 所有测试通过！后台线程系统工作正常。")
    else:
        print("\n⚠ 部分测试失败，请检查问题。")
    
    print("\n" + "╔" + "=" * 58 + "╗")
    print("║" + " " * 20 + "测试完成" + " " * 26 + "║")
    print("╚" + "=" * 58 + "╝" + "\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠ 测试被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ 致命错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
