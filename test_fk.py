import rtde_receive
import numpy as np
import scipy.spatial.transform as st

def ur7e_fk(joints):
    """
    Forward kinematics for UR7E.
    joints: [q1, q2, q3, q4, q5, q6] in radians
    Returns: [x, y, z, rx, ry, rz] (position in m, rotvec)
    """
    q1, q2, q3, q4, q5, q6 = joints
    
    # UR7E DH parameters (same as UR5)
    d1 = 0.089159
    a2 = -0.42500
    a3 = -0.39225
    d4 = 0.10915
    d5 = 0.09465
    d6 = 0.0823
    
    # Transformation matrices
    T01 = np.array([
        [np.cos(q1), -np.sin(q1), 0, 0],
        [np.sin(q1), np.cos(q1), 0, 0],
        [0, 0, 1, d1],
        [0, 0, 0, 1]
    ])
    
    T12 = np.array([
        [np.cos(q2), -np.sin(q2), 0, a2*np.cos(q2)],
        [0, 0, 1, a2*np.sin(q2)],
        [-np.sin(q2), -np.cos(q2), 0, 0],
        [0, 0, 0, 1]
    ])
    
    T23 = np.array([
        [np.cos(q3), -np.sin(q3), 0, a3*np.cos(q3)],
        [0, 0, 1, a3*np.sin(q3)],
        [-np.sin(q3), -np.cos(q3), 0, 0],
        [0, 0, 0, 1]
    ])
    
    T34 = np.array([
        [np.cos(q4), -np.sin(q4), 0, 0],
        [0, 0, 1, d4],
        [-np.sin(q4), -np.cos(q4), 0, 0],
        [0, 0, 0, 1]
    ])
    
    T45 = np.array([
        [np.cos(q5), -np.sin(q5), 0, 0],
        [0, 0, -1, -d5],
        [np.sin(q5), np.cos(q5), 0, 0],
        [0, 0, 0, 1]
    ])
    
    T56 = np.array([
        [np.cos(q6), -np.sin(q6), 0, 0],
        [0, 0, 1, d6],
        [-np.sin(q6), -np.cos(q6), 0, 0],
        [0, 0, 0, 1]
    ])
    
    T06 = T01 @ T12 @ T23 @ T34 @ T45 @ T56
    
    position = T06[:3, 3]
    rotation_matrix = T06[:3, :3]
    rotvec = st.Rotation.from_matrix(rotation_matrix).as_rotvec()
    
    return np.concatenate([position, rotvec])

def test_fk(robot_ip='192.168.1.100'):
    """
    Test FK by comparing computed pose with actual TCP pose from UR7E.
    """
    # Connect to robot
    rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)
    
    # Read current joint angles and TCP pose
    actual_q = rtde_r.getActualQ()
    actual_tcp_pose = rtde_r.getActualTCPPose()
    
    # Compute FK
    computed_pose = ur7e_fk(actual_q)
    
    # Compare
    position_diff = np.linalg.norm(computed_pose[:3] - actual_tcp_pose[:3])
    rot_diff = np.linalg.norm(computed_pose[3:] - actual_tcp_pose[3:])
    
    print("Actual Joints:", actual_q)
    print("Actual TCP Pose:", actual_tcp_pose)
    print("Computed Pose:", computed_pose)
    print("Position Difference (m):", position_diff)
    print("Rotation Difference (rad):", rot_diff)
    
    # Close connection
    rtde_r.disconnect()
    
    if position_diff < 0.001 and rot_diff < 0.01:  # Tolerances
        print("FK is correct!")
    else:
        print("FK may have errors. Check parameters.")

if __name__ == "__main__":
    # Replace with your robot IP
    robot_ip = input("Enter UR7E robot IP (default 192.168.1.100): ").strip() or '192.168.1.100'
    test_fk(robot_ip)