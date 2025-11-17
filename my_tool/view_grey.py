import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# 1. 读取 NIfTI 文件
nifti_path = r'D:\data\DLdata\segment_data\norm_gz\12008.nii.gz'  # 替换为你的文件路径
img = nib.load(nifti_path)
data = img.get_fdata()

# 2. 将数据展平成一维数组，并去除无效值（如0或NaN）
data_1d = data.flatten()
data_1d = data_1d[~np.isnan(data_1d)]  # 去除NaN
data_1d = data_1d[data_1d > 0]        # 可选：只考虑大于0的灰度值（根据你的实际需要）

# 3. 绘制直方图
plt.figure(figsize=(8, 6))
plt.hist(data_1d, bins=100, color='blue', alpha=0.7)
plt.title('Gray Value Distribution Histogram')
plt.xlabel('Gray Value')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()