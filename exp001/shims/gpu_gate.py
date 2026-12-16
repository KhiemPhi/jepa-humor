"""Stand-in for the unreleased gpu_gate module (pretrain_x.py:116). The original waits for free GPU memory on a shared machine; it has no effect on training."""
def wait_for_gpu(*a, **k): pass
