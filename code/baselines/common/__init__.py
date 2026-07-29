"""Khung train/eval DÙNG CHUNG cho mọi baseline (trích từ các notebook code/*.ipynb).

QUAN TRỌNG (MIG): phải đặt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False TRƯỚC khi
torch khởi tạo CUDA allocator, nếu không sẽ crash
  "NVML_SUCCESS == r INTERNAL ASSERT FAILED ... CUDACachingAllocator.cpp:844"
vì expandable_segments gọi NVML mà H100 MIG không cho phép. File __init__ này được import
trước common.runner/src.model (nơi import torch) nên đặt ở đây là an toàn cho mọi entrypoint.


Mọi baseline chỉ khác nhau ở phần MODEL. Toàn bộ data pipeline, vòng lặp train,
checkpoint/resume, metric ordinal (acc/QWK/MAE) và eval đầy đủ nằm ở đây.
Mỗi folder model chỉ cần cung cấp một hàm `build_model(cfg)` rồi gọi `common.runner.run`.
"""

import os

# setdefault: tôn trọng giá trị người dùng tự đặt bên ngoài.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
