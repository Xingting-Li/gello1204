# 数据采集指南
**激活环境**
conda activate robodiff
**运行数据采集脚本**
python my_real_robot_force.py -o demo_data_test_2 --robot_ip 192.168.3.4 --frequency 10 --tcp_force_frequency 60
**脚本使用方法**
C - 开始录制episode
S - 停止录制并保存
Q - 退出程序
Backspace - 删除最近的episode

# 数据查看指南
**运行以下脚本来进行数据可视化**
python visualize_episode_web.py demo_data_train
