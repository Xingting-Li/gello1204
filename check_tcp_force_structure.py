import zarr
import numpy as np

store = zarr.open('demo_data_test_23/tcp_force_data.zarr', 'r')
print('TCP Force Store结构:')
print('Groups:', list(store.keys()) if hasattr(store, 'keys') else 'Not a group')

tcp_force = store['tcp_force'] if 'tcp_force' in store else None
timestamp = store['timestamp'] if 'timestamp' in store else None

print('\nTCP Force Group:')
if tcp_force and hasattr(tcp_force, 'keys'):
    episodes = list(tcp_force.keys())
    print(f'  Episodes: {episodes}')
else:
    print('  Episodes: None')

print('\nTimestamp Group:')
if timestamp and hasattr(timestamp, 'keys'):
    episodes = list(timestamp.keys())
    print(f'  Episodes: {episodes}')
else:
    print('  Episodes: None')

if tcp_force and hasattr(tcp_force, 'keys'):
    print('\n详细信息:')
    for ep in tcp_force.keys():
        if ep in timestamp:
            print(f'  Episode {ep}:')
            print(f'    tcp_force shape: {tcp_force[ep].shape}')
            print(f'    timestamp shape: {timestamp[ep].shape}')
            if tcp_force[ep].shape[0] > 0:
                print(f'    tcp_force 前3条: {tcp_force[ep][:3]}')
                print(f'    timestamp 前3条: {timestamp[ep][:3]}')
