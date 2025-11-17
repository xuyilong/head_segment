# 定义3D UNet模型
import torch
from monai.losses import DiceCELoss, DiceFocalLoss
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.metrics import SurfaceDistanceMetric
from monai.networks.nets import UNet, UNETR
from torch import nn
from torch.optim import Adam

from network.deeplabv3_3d import DeepLabV3_3D

# unet网络
def get_model_unet():
    model = UNet(
        spatial_dims=3,  # 3D数据
        in_channels=1,  # 输入通道数（灰度图像）
        out_channels=1,  # 输出通道数（二分类任务）
        channels=(16, 32, 64, 128),  # 各层特征通道数
        strides=(2, 2, 2),  # 下采样步长
        num_res_units=2  # 残差单元数量
    ).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    loss_function = DiceFocalLoss(
        sigmoid=True, 
        lambda_dice=0.3,
        lambda_focal=0.7,
        gamma=3.0
    )
    optimizer = Adam(model.parameters(), lr=1e-4)
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    asd_metric = SurfaceDistanceMetric()
    return model, loss_function, optimizer, dice_metric, asd_metric

def get_model_unetr():
    model = UNETR(
        spatial_dims=3,
        in_channels=1,  # 输入通道数
        out_channels=1,  # 输出通道数（分割类别数）
        img_size=(256, 256, 256),  # 输入图像大小
        feature_size=16,  # 特征大小
        hidden_size=768,  # Transformer隐藏层大小
        mlp_dim=3072,  # MLP维度
        num_heads=12,  # 注意力头数
    ).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    loss_function = DiceCELoss(include_background=True, sigmoid=True)
    optimizer = Adam(model.parameters(), lr=1e-4)
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    return model, loss_function, optimizer, dice_metric

def get_model_deeplab():
    num_classes = 1  # Number of classes. (= number of output channel)
    input_channels = 1  # Number of input channel
    resnet = 'resnet18_os16'  # Base resnet architecture ('resnet18_os16', 'resnet34_os16', 'resnet50_os16', 'resnet101_os16', 'resnet152_os16', 'resnet18_os8', 'resnet34_os8')
    # resnet = 'resnet34_os8'
    last_activation = 'None'  # 'softmax', 'sigmoid' or None

    model = DeepLabV3_3D(num_classes=num_classes, input_channels=input_channels, resnet=resnet,
                         last_activation=last_activation)

    model = model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    loss_function = DiceCELoss(include_background=True, sigmoid=True)
    optimizer = Adam(model.parameters(), lr=1e-4)
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    return model, loss_function, optimizer, dice_metric