#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强的 GELLO 关节角度读取脚本
包含详细的错误处理和调试信息
"""

import time
import numpy as np
import glob
from gello.agents.gello_agent import GelloAgent, DynamixelRobotConfig

def test_with_fake_driver():
    """测试使用假驱动"""
    print("\n=== 测试假驱动模式 ===")
    
    try:
        # 创建自定义配置，强制使用假驱动
        config = DynamixelRobotConfig(
            joint_ids=(1, 2, 3, 4, 5, 6),
            joint_offsets=(0, np.pi/2, np.pi/2, np.pi/2, 0, np.pi/2),
            joint_signs=(1, 1, -1, 1, 1, 1),
            gripper_config=(7, 150, 201),
        )
        
        from gello.robots.dynamixel import DynamixelRobot
        
        # 创建假机器人（real=False）
        robot = DynamixelRobot(
            joint_ids=config.joint_ids,
            joint_offsets=list(config.joint_offsets),
            real=False,  # 使用假驱动
            joint_signs=list(config.joint_signs),
            port="/dev/null",  # 假端口
            gripper_config=config.gripper_config,
        )
        
        print("✓ 假驱动创建成功")
        
        # 测试获取关节状态
        joint_state = robot.get_joint_state()
        print(f"假驱动关节状态: {joint_state}")
        print(f"关节数量: {len(joint_state)}")
        
        return True
        
    except Exception as e:
        print(f"❌ 假驱动测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_with_different_baudrates(port):
    """尝试不同波特率初始化GELLO"""
    print(f"\n=== 测试不同波特率 ===")
    
    baudrates = [57600, 115200, 1000000, 2000000]
    
    for baudrate in baudrates:
        print(f"\n--- 尝试波特率: {baudrate} ---")
        
        try:
            # 创建自定义配置
            config = DynamixelRobotConfig(
                joint_ids=(1, 2, 3, 4, 5, 6),
                joint_offsets=(0, np.pi/2, np.pi/2, np.pi/2, 0, np.pi/2),
                joint_signs=(1, 1, -1, 1, 1, 1),
                gripper_config=(7, 150, 201),
            )
            
            from gello.robots.dynamixel import DynamixelRobot
            
            # 直接创建DynamixelRobot并指定波特率
            robot = DynamixelRobot(
                joint_ids=config.joint_ids,
                joint_offsets=list(config.joint_offsets),
                real=True,
                joint_signs=list(config.joint_signs),
                port=port,
                gripper_config=config.gripper_config,
                baudrate=baudrate,  # 指定波特率
            )
            
            print(f"✓ 波特率 {baudrate} 初始化成功！")
            
            # 尝试读取关节状态
            joint_state = robot.get_joint_state()
            print(f"关节状态: {joint_state}")
            
            robot.close()
            return baudrate
            
        except Exception as e:
            print(f"❌ 波特率 {baudrate} 失败: {e}")
            
    return None

def test_manual_driver_init(port):
    """手动初始化驱动进行详细测试"""
    print(f"\n=== 手动驱动初始化测试 ===")
    
    try:
        from gello.dynamixel.driver import DynamixelDriver
        
        # 测试不同的配置
        configs_to_test = [
            {"ids": [1, 2, 3, 4, 5, 6, 7], "baudrate": 57600},
            {"ids": [1, 2, 3, 4, 5, 6], "baudrate": 57600},
            {"ids": [1, 2, 3], "baudrate": 57600},
            {"ids": [1], "baudrate": 57600},
            {"ids": [1, 2, 3, 4, 5, 6], "baudrate": 115200},
            {"ids": [1, 2, 3, 4, 5, 6], "baudrate": 1000000},
        ]
        
        for config in configs_to_test:
            print(f"\n--- 测试配置: IDs={config['ids']}, 波特率={config['baudrate']} ---")
            
            try:
                driver = DynamixelDriver(
                    ids=config["ids"],
                    port=port,
                    baudrate=config["baudrate"],
                    max_retries=1,  # 减少重试次数以加快测试
                    use_fake_fallback=False,  # 不使用假驱动
                )
                
                if not driver._is_fake:
                    print("✓ 真实驱动初始化成功！")
                    
                    # 尝试读取关节角度
                    try:
                        joints = driver.get_joints()
                        print(f"关节角度: {joints}")
                        driver.close()
                        return config
                    except Exception as read_e:
                        print(f"读取关节失败: {read_e}")
                        driver.close()
                else:
                    print("使用了假驱动")
                    
            except Exception as e:
                print(f"❌ 配置失败: {e}")
        
        print("❌ 所有配置都失败了")
        return None
        
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return None

def main():
    print("增强的 GELLO 设备测试")
    print("=" * 50)
    
    # 1. 查找端口
    usb_ports = glob.glob("/dev/serial/by-id/*")
    print(f"发现端口: {usb_ports}")
    
    if len(usb_ports) == 0:
        print("未找到 GELLO 设备端口")
        return
    
    gello_port = usb_ports[0]  # 使用第一个端口
    print(f"使用端口: {gello_port}")
    
    # 2. 测试假驱动
    print("\n" + "="*50)
    if test_with_fake_driver():
        print("✓ 假驱动测试通过，说明代码逻辑正常")
    else:
        print("❌ 假驱动测试失败，代码可能有问题")
        return
    
    # 3. 手动驱动测试
    print("\n" + "="*50)
    working_config = test_manual_driver_init(gello_port)
    
    if working_config:
        print(f"\n✓ 找到可用配置: {working_config}")
        print("\n建议修改您的代码使用以下参数：")
        print(f"  - 端口: {gello_port}")
        print(f"  - 波特率: {working_config['baudrate']}")
        print(f"  - 舵机IDs: {working_config['ids']}")
        
        # 4. 尝试标准GELLO代理
        print("\n尝试使用标准GELLO代理...")
        try:
            config = DynamixelRobotConfig(
                joint_ids=working_config['ids'],
                joint_offsets=[0] * len(working_config['ids']),
                joint_signs=[1] * len(working_config['ids']),
                gripper_config=(working_config['ids'][-1] + 1, 150, 201) if len(working_config['ids']) < 7 else (8, 150, 201),
            )
            
            gello_agent = GelloAgent(port=gello_port, dynamixel_config=config)
            print("✓ GELLO代理初始化成功！")
            
            # 读取几次关节角度
            for i in range(5):
                obs = {}
                joint_angles = gello_agent.act(obs)
                print(f"读取 {i+1}: {np.degrees(joint_angles)}")
                time.sleep(0.5)
                
        except Exception as e:
            print(f"❌ GELLO代理失败: {e}")
    else:
        print("\n❌ 未找到任何可用配置")
        print("\n可能的问题：")
        print("1. GELLO设备未通电")
        print("2. 舵机未正确连接")
        print("3. 硬件故障")
        print("4. 需要不同的舵机ID配置")
        
        # 5. 提供故障排除建议
        print(f"\n故障排除建议：")
        print("1. 检查GELLO设备电源指示灯是否亮起")
        print("2. 检查所有舵机是否牢固连接到GELLO控制器")
        print("3. 尝试重新插拔USB连接线")
        print("4. 检查舵机是否需要外部供电")
        print("5. 确认舵机型号和ID配置")

if __name__ == "__main__":
    main()