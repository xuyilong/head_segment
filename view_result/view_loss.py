import re
import matplotlib.pyplot as plt

# 文件路径
# d_file_path = "../result/result_norm_deeplab100.txt"
# u_file_path = "../result/result_norm_unet_100_data.txt"
# r_file_path = "../result/result_norm_unetr_50_data.txt"

d_file_path = "../result/result_old_deeplab100.txt"
u_file_path = "../result/result_old_unet_100_data.txt"
r_file_path = "../result/result_old_unetr_50_data.txt"

# 用于存储 Train Loss 的列表
d_train_losses = []
u_train_losses = []
r_train_losses = []

# 正则表达式匹配 Train Loss
# pattern = r"Train Loss\(\d+\): ([\d\.]+)"
pattern = r"Val Dice\(\d+\) : ([\d\.]+)"

# 读取文件并提取 Train Loss
with open(d_file_path, "r") as file:
    for line in file:
        match = re.search(pattern, line)
        if match:
            d_train_losses.append(float(match.group(1)))
with open(u_file_path, "r") as file:
    for line in file:
        match = re.search(pattern, line)
        if match:
            u_train_losses.append(float(match.group(1)))
with open(r_file_path, "r") as file:
    for line in file:
        match = re.search(pattern, line)
        if match:
            r_train_losses.append(float(match.group(1)))

epochs = range(1, 101)
epochs50 = range(1, 51)

plt.plot(epochs, d_train_losses, label='DeepLab', color='red', marker='o')
plt.plot(epochs, u_train_losses, label='U-Net', color='blue', marker='s')
plt.plot(epochs50, r_train_losses, label='UNETR', color='green', marker='^')
plt.ylim(0.85, 1)
# 添加标题、轴标签和图例
plt.title('Aging Dataset DICE Visualization')
plt.xlabel('Epochs')
plt.ylabel('DICE')
plt.legend()

# 显示网格线
plt.grid(True)

# 显示图像
plt.show()