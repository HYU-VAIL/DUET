"""The tests run on the CPU: Triton interprets its kernels when TRITON_INTERPRET is set."""
import os
import sys
from pathlib import Path

os.environ['TRITON_INTERPRET'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
