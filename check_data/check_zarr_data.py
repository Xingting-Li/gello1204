#!/usr/bin/env python3
"""Check what data is in the zarr file"""
import zarr
import sys

zarr_path = sys.argv[1] if len(sys.argv) > 1 else 'test_output/replay_buffer.zarr'

print("Checking zarr file: {}".format(zarr_path))
print("=" * 60)

root = zarr.open(zarr_path, 'r')

print("\nRoot groups:")
for key in root.keys():
    print("  - {}".format(key))

if 'data' in root:
    print("\nData keys:")
    for key in root['data'].keys():
        item = root['data'][key]
        print("  - {}: shape={}, dtype={}".format(key, item.shape, item.dtype))

if 'meta' in root:
    print("\nMeta keys:")
    for key in root['meta'].keys():
        item = root['meta'][key]
        print("  - {}: shape={}, dtype={}".format(key, item.shape, item.dtype))
        if key == 'episode_ends':
            print("    Values: {}".format(item[:]))

print("\n" + "=" * 60)
print("Summary:")
if 'data' in root and len(root['data'].keys()) > 0:
    print("✓ Data exists!")
    total_samples = 0
    for key in root['data'].keys():
        total_samples = max(total_samples, root['data'][key].shape[0])
    print("  Total samples: {}".format(total_samples))
else:
    print("✗ No data found!")
