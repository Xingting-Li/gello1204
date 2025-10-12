from utils.pyDHgripper.pyDHgripper import AG95
import time

# Initialize gripper
gripper = AG95(port='/dev/ttyUSB0')

# Set target position
target_pos = 0
gripper.set_pos(target_pos)
time.sleep(2)  # Wait for 2 seconds to allow movement
target_pos = 0
gripper.set_pos(target_pos)

while True:
    print('')

# # Read position multiple times to see movement
# for i in range(10):
#     current_pos = gripper.read_pos()
#     print(f"Current position: {current_pos}")
#     time.sleep(0.1)

# # Final position reading
# final_pos = gripper.read_pos()
# print(f"\nTarget position: {target_pos}")
# print(f"Final position: {final_pos}")
