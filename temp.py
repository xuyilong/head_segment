import os

# 方法1：根据 CPU 核心数
num_cores = os.cpu_count()
num_workers = min(num_cores // 2, 8)  # 一般不超过 8

# 方法2：测试最佳值
# 从 0, 2, 4, 6, 8 依次测试，看哪个训练速度最快

print(f"推荐 num_workers: {num_cores}")