#!/usr/bin/env python3
"""快速测试my_real_robot_force.py的语法"""
import sys
print("Testing Python syntax...")
try:
    with open('my_real_robot_force.py', 'r') as f:
        code = f.read()
    compile(code, 'my_real_robot_force.py', 'exec')
    print("✓ Syntax is valid!")
except SyntaxError as e:
    print("✗ Syntax error found:")
    print("  Line {}: {}".format(e.lineno, e.msg))
    print("  Text: {}".format(e.text))
    sys.exit(1)
