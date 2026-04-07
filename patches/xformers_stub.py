"""Create a stub xformers package so audiocraft can import without CUDA."""
import site
import os

site_dir = site.getsitepackages()[0]
xformers_dir = os.path.join(site_dir, "xformers")
os.makedirs(xformers_dir, exist_ok=True)

# __init__.py
with open(os.path.join(xformers_dir, "__init__.py"), "w") as f:
    f.write("# Stub xformers for macOS ARM64\n")

# ops.py
with open(os.path.join(xformers_dir, "ops.py"), "w") as f:
    f.write("""import torch

class LowerTriangularMask:
    pass

def unbind(x, dim=0):
    return torch.unbind(x, dim=dim)

def memory_efficient_attention(*args, **kwargs):
    raise NotImplementedError("xformers not available on macOS")
""")

print("xformers stub created at:", xformers_dir)
