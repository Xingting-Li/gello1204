#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GELLO 基本通信测试
测试是否能与GELLO设备进行基本的串口通信
"""

import serial
import time
import glob

def test_basic_communication():
    """测试基本串口通信"""
    print("GELLO 基本通信测试")
    print("=" * 40)
    
    # 查找端口
    usb_ports = glob.glob("/dev/serial/by-id/*")
    print(f"发现端口: {usb_ports}")
    
    if not usb_ports:
        print("❌ 未发现端口")
        return
        
    port = usb_ports[0]
    print(f"测试端口: {port}")
    
    # 测试不同波特率
    baudrates = [9600, 57600, 115200, 1000000]
    
    for baudrate in baudrates:
        print(f"\n--- 测试波特率: {baudrate} ---")
        
        try:
            # 打开串口
            ser = serial.Serial(
                port=port,
                baudrate=baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=1,
                xonxoff=False,
                rtscts=False,
                dsrdtr=False
            )
            
            print(f"✓ 串口已打开: {ser.name}")
            print(f"  波特率: {ser.baudrate}")
            print(f"  超时: {ser.timeout}秒")
            
            # 清空缓冲区
            ser.reset_input_buffer()
            ser.reset_output_buffer()
            
            # 发送一些测试数据
            test_commands = [
                b'\xFF\xFF\x01\x02\x01\xFB',  # 简单的ping命令
                b'\xFF\xFF\x01\x04\x02\x00\xF7',  # 读取命令
            ]
            
            for i, cmd in enumerate(test_commands):
                print(f"  发送测试命令 {i+1}: {cmd.hex()}")
                ser.write(cmd)
                time.sleep(0.1)
                
                # 尝试读取响应
                response = ser.read(20)
                if response:
                    print(f"  收到响应: {response.hex()}")
                else:
                    print(f"  无响应")
            
            # 检查是否有任何数据可读
            ser.timeout = 0.1
            any_data = ser.read(100)
            if any_data:
                print(f"  缓冲区中的数据: {any_data.hex()}")
            else:
                print("  无缓冲数据")
            
            ser.close()
            print(f"✓ 串口已关闭")
            
        except serial.SerialException as e:
            print(f"❌ 串口错误: {e}")
        except Exception as e:
            print(f"❌ 其他错误: {e}")

def test_dynamixel_protocol():
    """测试Dynamixel协议通信"""
    print(f"\n{'='*40}")
    print("Dynamixel 协议测试")
    print("=" * 40)
    
    try:
        from dynamixel_sdk import PortHandler, PacketHandler
        from dynamixel_sdk.robotis_def import COMM_SUCCESS
        
        usb_ports = glob.glob("/dev/serial/by-id/*")
        if not usb_ports:
            print("❌ 未发现端口")
            return
            
        port = usb_ports[0]
        print(f"测试端口: {port}")
        
        # 测试Dynamixel协议
        portHandler = PortHandler(port)
        packetHandler = PacketHandler(2.0)  # Protocol 2.0
        
        baudrates = [57600, 115200, 1000000]
        
        for baudrate in baudrates:
            print(f"\n--- Dynamixel 波特率: {baudrate} ---")
            
            if not portHandler.openPort():
                print(f"❌ 无法打开端口")
                continue
                
            if not portHandler.setBaudRate(baudrate):
                print(f"❌ 无法设置波特率")
                portHandler.closePort()
                continue
            
            print(f"✓ Dynamixel 连接成功，波特率: {baudrate}")
            
            # 尝试广播ping
            print("  发送广播ping...")
            for servo_id in [1, 2, 3, 254]:  # 254是广播ID
                model_number, dxl_comm_result, dxl_error = packetHandler.read2ByteTxRx(
                    portHandler, servo_id, 0  # 地址 0 是模型号
                )
                
                print(f"    ID {servo_id}: comm_result={dxl_comm_result}, error={dxl_error}, model={model_number}")
                
                if dxl_comm_result == COMM_SUCCESS:
                    print(f"    ✓ ID {servo_id} 响应正常")
                elif dxl_comm_result == -3001:
                    print(f"    ⚠️  ID {servo_id} 通信超时")
                else:
                    print(f"    ❌ ID {servo_id} 通信错误")
            
            portHandler.closePort()
            
    except ImportError:
        print("❌ dynamixel_sdk 未安装")
    except Exception as e:
        print(f"❌ Dynamixel 测试失败: {e}")

def check_power_status():
    """检查电源状态提示"""
    print(f"\n{'='*40}")
    print("电源检查提示")
    print("=" * 40)
    
    print("请检查以下项目：")
    print("1. ✓ GELLO 设备是否已连接电源适配器")
    print("2. ✓ 电源指示灯是否亮起")
    print("3. ✓ USB 连接线是否牢固")
    print("4. ✓ 舵机是否已正确连接到 GELLO 控制器")
    print("5. ✓ 舵机是否有独立供电（如果需要）")
    
    print("\n如果GELLO设备有电源开关，请确保已打开")
    print("如果设备需要初始化时间，请等待10-30秒后重试")

if __name__ == "__main__":
    # 运行所有测试
    test_basic_communication()
    test_dynamixel_protocol()
    check_power_status()
    
    print(f"\n{'='*40}")
    print("测试完成")
    print("=" * 40)