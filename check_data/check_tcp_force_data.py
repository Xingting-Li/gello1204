#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Check 120Hz TCP force data in zarr format"""
import sys
import zarr
import numpy as np

def check_tcp_force_data(zarr_path):
    """Check the contents of TCP force zarr file"""
    print("Checking TCP force data: {}".format(zarr_path))
    print("=" * 60)
    
    try:
        # Open zarr store
        store = zarr.open(zarr_path, 'r')
        
        # Check tcp_force dataset
        if 'tcp_force' in store:
            tcp_force = store['tcp_force']
            print("\nTCP Force Data:")
            print("  Shape: {}".format(tcp_force.shape))
            print("  Dtype: {}".format(tcp_force.dtype))
            print("  Total samples: {}".format(len(tcp_force)))
            
            if len(tcp_force) > 0:
                print("\n  First sample: {}".format(tcp_force[0]))
                print("  Last sample: {}".format(tcp_force[-1]))
                
                # Statistics
                print("\n  Statistics (per axis):")
                for i, axis in enumerate(['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']):
                    data = tcp_force[:, i]
                    print("    {}: mean={:.3f}, std={:.3f}, min={:.3f}, max={:.3f}".format(
                        axis, np.mean(data), np.std(data), np.min(data), np.max(data)))
        else:
            print("\n  No tcp_force data found!")
        
        # Check timestamp dataset
        if 'timestamp' in store:
            timestamp = store['timestamp']
            print("\nTimestamp Data:")
            print("  Shape: {}".format(timestamp.shape))
            print("  Total samples: {}".format(len(timestamp)))
            
            if len(timestamp) > 1:
                dt = np.diff(timestamp)
                avg_dt = np.mean(dt)
                avg_freq = 1.0 / avg_dt if avg_dt > 0 else 0
                print("  Average dt: {:.6f}s".format(avg_dt))
                print("  Average frequency: {:.2f}Hz".format(avg_freq))
                print("  Duration: {:.2f}s".format(timestamp[-1] - timestamp[0]))
        else:
            print("\n  No timestamp data found!")
        
        # Check episode_ends attribute
        if hasattr(store, 'attrs') and 'episode_ends' in store.attrs:
            episode_ends = store.attrs['episode_ends']
            print("\nEpisode Information:")
            print("  Number of episodes: {}".format(len(episode_ends)))
            print("  Episode ends: {}".format(episode_ends))
            
            if len(episode_ends) > 0:
                print("\n  Samples per episode:")
                prev_end = 0
                for i, end in enumerate(episode_ends):
                    n_samples = end - prev_end
                    duration = (timestamp[end-1] - timestamp[prev_end]) if len(timestamp) > end else 0
                    print("    Episode {}: {} samples, {:.2f}s".format(i, n_samples, duration))
                    prev_end = end
        else:
            print("\n  No episode information found!")
        
        print("\n" + "=" * 60)
        print("Summary:")
        if 'tcp_force' in store and len(store['tcp_force']) > 0:
            print("  Data exists and looks good!")
            print("  Total samples: {}".format(len(store['tcp_force'])))
            if 'timestamp' in store and len(store['timestamp']) > 1:
                duration = store['timestamp'][-1] - store['timestamp'][0]
                avg_freq = len(store['tcp_force']) / duration if duration > 0 else 0
                print("  Average frequency: {:.2f}Hz".format(avg_freq))
        else:
            print("  No data found!")
        
    except Exception as e:
        print("\nError reading zarr file: {}".format(e))
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python check_tcp_force_data.py <tcp_force_data.zarr>")
        print("Example: python check_tcp_force_data.py data_collection/tcp_force/tcp_force_data.zarr")
        sys.exit(1)
    
    zarr_path = sys.argv[1]
    check_tcp_force_data(zarr_path)
