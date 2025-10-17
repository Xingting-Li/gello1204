import rtde_receive
import numpy as np
import scipy.spatial.transform as st

def ur7e_fk(joints):
    """
    Forward kinematics for UR7E using Modified DH parameters.
    joints: [q1, q2, q3, q4, q5, q6] in radians
    Returns: [x, y, z, rx, ry, rz] (position in m, rotvec)
    """
    q1, q2, q3, q4, q5, q6 = joints
    
    # UR7E Modified DH parameters (from UR documentation)
    # Joint i: a[i-1], d[i], alpha[i-1], theta[i]
    d = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
    a = [0, -0.425, -0.3922, 0, 0, 0]
    alpha = [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0]
    
    # Modified DH transformation: Rz(theta) * Tz(d) * Tx(a) * Rx(alpha)
    def dh_transform(theta, d, a, alpha):
        ct = np.cos(theta)
        st = np.sin(theta)
        ca = np.cos(alpha)
        sa = np.sin(alpha)
        
        return np.array([
            [ct, -st*ca, st*sa, a*ct],
            [st, ct*ca, -ct*sa, a*st],
            [0, sa, ca, d],
            [0, 0, 0, 1]
        ])
    
    # Compute transformations for each joint
    T01 = dh_transform(q1, d[0], a[0], alpha[0])
    T12 = dh_transform(q2, d[1], a[1], alpha[1])
    T23 = dh_transform(q3, d[2], a[2], alpha[2])
    T34 = dh_transform(q4, d[3], a[3], alpha[3])
    T45 = dh_transform(q5, d[4], a[4], alpha[4])
    T56 = dh_transform(q6, d[5], a[5], alpha[5])
    
    # Complete transformation
    T06 = T01 @ T12 @ T23 @ T34 @ T45 @ T56
    
    position = T06[:3, 3]
    rotation_matrix = T06[:3, :3]
    rotvec = st.Rotation.from_matrix(rotation_matrix).as_rotvec()
    
    return np.concatenate([position, rotvec])

def test_fk(robot_ip='192.168.1.100', tcp_offset=0.13):
    """
    Test FK by comparing computed pose with actual TCP pose from UR7E.
    tcp_offset: TCP offset in Z direction (in meters)
    """
    # Connect to robot
    rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)
    
    # Read current joint angles and TCP pose
    actual_q = rtde_r.getActualQ()
    actual_tcp_pose = rtde_r.getActualTCPPose()
    
    # Compute FK (without TCP offset)
    computed_pose_base = ur7e_fk(actual_q)
    
    # Add TCP offset in tool Z direction
    # The TCP offset is along the tool's Z-axis
    rotation_matrix = st.Rotation.from_rotvec(computed_pose_base[3:]).as_matrix()
    tcp_offset_vector = rotation_matrix @ np.array([0, 0, tcp_offset])
    computed_pose = computed_pose_base.copy()
    computed_pose[:3] += tcp_offset_vector
    
    # Compare
    position_diff = np.linalg.norm(computed_pose[:3] - actual_tcp_pose[:3])
    rot_diff = np.linalg.norm(computed_pose[3:] - actual_tcp_pose[3:])
    
    print("Actual Joints:", actual_q)
    print("Actual TCP Pose:", actual_tcp_pose)
    print("Computed Pose (base):", computed_pose_base)
    print(f"TCP Offset applied: {tcp_offset}m along tool Z-axis")
    print("Computed Pose (with offset):", computed_pose)
    print("Position Difference (m):", position_diff)
    print("Rotation Difference (rad):", rot_diff)
    
    # Close connection
    rtde_r.disconnect()
    
    if position_diff < 0.005 and rot_diff < 0.01:  # Tolerances: 5mm position, 0.01 rad rotation
        print("✓ FK is correct!")
        return True
    else:
        print("⚠ FK may have errors. Check parameters.")
        return False

if __name__ == "__main__":
    # Replace with your robot IP
    robot_ip = input("Enter UR7E robot IP (default 192.168.1.100): ").strip() or '192.168.1.100'
    test_fk(robot_ip)