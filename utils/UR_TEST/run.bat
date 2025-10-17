@echo off
echo UR5E机械臂控制程序
echo ==================
echo.
echo 请选择要运行的程序:
echo.
echo === 数据读取 ===
echo 1. RTDE高级版本 (推荐，需要ur-rtde库)
echo 2. 原生Socket简化版本 (无需额外依赖)
echo 3. 原生Socket完整版本
echo.
echo === 导纳力控制 ===
echo 4. 简化导纳控制 (回到初始位姿)
echo 5. 完整导纳控制 (高级功能)
echo 6. 目标导纳控制 (移动到指定位姿)
echo 7. 简单目标控制 (快速版)
echo.
echo === 其他 ===
echo 8. 安装RTDE库
echo 9. 退出
echo.

:start
set /p choice=请输入选择 (1-9): 

if "%choice%"=="1" (
    echo 运行RTDE高级版本...
    python ur_advanced.py
) else if "%choice%"=="2" (
    echo 运行简化版本...
    python ur_simple.py
) else if "%choice%"=="3" (
    echo 运行原生Socket完整版本...
    python 1.py
) else if "%choice%"=="4" (
    echo 运行简化导纳控制 (回到初始位姿)...
    echo 注意：请确保机械臂周围安全，准备好紧急停止！
    pause
    python simple_admittance.py
) else if "%choice%"=="5" (
    echo 运行完整导纳控制...
    echo 注意：请确保机械臂周围安全，准备好紧急停止！
    pause
    python admittance_control.py
) else if "%choice%"=="6" (
    echo 运行目标导纳控制 (可设置目标位姿)...
    echo 注意：请确保机械臂周围安全，准备好紧急停止！
    pause
    python target_admittance.py
) else if "%choice%"=="7" (
    echo 运行简单目标控制 (快速版)...
    echo 注意：请确保机械臂周围安全，准备好紧急停止！
    pause
    python simple_target.py
) else if "%choice%"=="8" (
    echo 安装RTDE库...
    pip install ur-rtde numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
    echo 安装完成!
    pause
    goto start
) else if "%choice%"=="9" (
    exit
) else (
    echo 无效选择，请重新选择
    pause
    goto start
)

pause