import sys
import os

print(f"Python executable: {sys.executable}")
print(f"CWD: {os.getcwd()}")
print("sys.path:")
for p in sys.path:
    print(p)

try:
    import pandas
    print(f"Pandas version: {pandas.__version__}")
    print(f"Pandas file: {pandas.__file__}")
except ImportError as e:
    print(f"Error importing pandas: {e}")
