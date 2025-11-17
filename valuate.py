import torch
from tqdm import tqdm

from data_pre import load_data
from model import get_model_unet, get_model_unetr, get_model_deeplab


def val_pop(population, model_name, pth_dir):
    train_loader, val_loader, _, _ = load_data(population)
    if model_name == 'unet':
        model, _, _, dice_metric = get_model_unet()
    elif model_name == 'unetr':
        model, _, _, dice_metric = get_model_unetr()
    elif model_name == 'deeplab':
        model, _, _, dice_metric = get_model_deeplab()
    else:
        print('No model named {}'.format(model_name))
        return

    state_dict = torch.load(pth_dir, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()
    val_dice = 0.0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with torch.no_grad():
        progress_bar = tqdm(train_loader, desc=f"loader_1:")
        for val_batch in progress_bar:
            val_inputs = val_batch["image"].to(device)
            val_labels = val_batch["label"].to(device)
            # 预测
            val_outputs = model(val_inputs)
            val_outputs = (val_outputs >= 0.5).float()
            # 计算Dice系数
            dice_metric(y_pred=val_outputs, y=val_labels)

        progress_bar_2 = tqdm(val_loader, desc=f"loader_2:")
        for val_batch in progress_bar_2:
            val_inputs = val_batch["image"].to(device)
            val_labels = val_batch["label"].to(device)
            # 预测
            val_outputs = model(val_inputs)
            val_outputs = (val_outputs >= 0.5).float()
            # 计算Dice系数
            dice_metric(y_pred=val_outputs, y=val_labels)

        # 汇总指标
        val_dice = dice_metric.aggregate().item()
        dice_metric.reset()

        print(f"Val Dice: {val_dice:.4f}")

if __name__ == '__main__':
    population = 'old'
    model_name = 'unet'
    pth_dir = '/outputs/result_old_unet100.pth'
    val_pop(population, model_name, pth_dir)
