import glob
import os

from monai.data import Dataset, DataLoader
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, Spacingd, ScaleIntensityd, Resized, ToTensord, \
    Orientationd, SpatialPadd
from natsort import natsort
from torch.utils.data import random_split

def get_trans():
    # 2. 定义专用变换管道 ---------------------------------------------
    target_shape = (256, 256, 256)  # 根据UNet需求调整
    preprocess_transforms = Compose([
        # 加载数据
        LoadImaged(keys=["image", "label"]),
        # 添加通道维度 (变为 1×H×W×D)
        EnsureChannelFirstd(keys=["image", "label"]),
        # 强度归一化
        ScaleIntensityd(keys=["image"], minv=0.0, maxv=1.0),
        # 尺寸标准化（保持空间信息的关键步骤）
        SpatialPadd(
            keys=["image", "label"],
            spatial_size=target_shape,
            mode='constant',
            constant_values=0,
        ),
        Orientationd(
            keys=["image", "label"],
            axcodes="RAS"
        ),
        # 转换为Tensor
        ToTensord(keys=["image", "label"])
    ])
    return preprocess_transforms

def load_data(population):

    data_dir = "data/"
    if population == 'norm':
        gz_dir = data_dir + 'image/norm/'
        seg_dir = data_dir + 'mask/norm/'
    else:
        gz_dir = data_dir + 'image/old/'
        seg_dir = data_dir + 'mask/old'
    image_paths = natsort.natsorted(glob.glob(os.path.join(gz_dir, '*.nii.gz')))
    label_paths = natsort.natsorted(glob.glob(os.path.join(seg_dir, '*.nii.gz')))
    data_dicts = [{"image": img, "label": lbl} for img, lbl in zip(image_paths, label_paths)]
    preprocess_transforms = get_trans()

    # 3. 创建数据集 --------------------------------------------------
    dataset = Dataset(data=data_dicts, transform=preprocess_transforms)
    n_val = int(len(dataset) * 0.1)

    # 强制分类
    # train, val = random_split(dataset, [n_train, n_val])
    train, val = dataset[:len(dataset) - n_val], dataset[len(dataset) - n_val:]

    train_name_list, val_name_list = [], []
    for ind in train.indices:
        train_name_list.append(image_paths[ind])
    for ind in val.indices:
        val_name_list.append(label_paths[ind])
    train_loader = DataLoader(train, batch_size=1, shuffle=False)
    val_loader = DataLoader(val, batch_size=1, shuffle=False)
    return train_loader, val_loader, train_name_list, val_name_list

if __name__ == '__main__':
    human = 'old'  # norm  old

    train_loader, val_loader, train_name_list, val_name_list = load_data(human)
