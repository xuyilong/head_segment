import sys
import time
import torch
from tqdm import tqdm

from model import get_model_unet,get_model_unetr, get_model_deeplab
from data_pre import load_data

def train(population , model_name, num_epochs=10):
    best_dice = 0.0
    train_loss_history = []
    val_dice_history = []

    train_loader, val_loader, train_name_list, val_name_list = load_data(population)
    if model_name == 'unet':
        model, loss_function, optimizer, dice_metric, asd_metric = get_model_unet()
    elif model_name == 'unetr':
        model, loss_function, optimizer, dice_metric = get_model_unetr()
    elif model_name == 'deeplab':
        model, loss_function, optimizer, dice_metric = get_model_deeplab()
    else:
        print('No model named {}'.format(model_name))
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    with open('result_' + population + '_' + model_name + str(num_epochs) +'.txt', 'w') as f:
        f.write("train_name:\n" + "\n".join(map(str, train_name_list)) + "\n\n")
        f.write("val_name:\n" + "\n".join(map(str, val_name_list)) + "\n\n")

    start_time = time.time()
     
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        epoch_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

        for batch in progress_bar:
            # 数据加载
            inputs = batch["image"].to(device)
            labels = batch["label"].to(device)

            # 梯度清零
            optimizer.zero_grad()
            # 前向传播
            outputs = model(inputs)

            # 计算损失
            loss = loss_function(outputs, labels)

            # 反向传播
            loss.backward()
            optimizer.step()

            # 记录损失
            epoch_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        # 计算平均训练损失
        avg_train_loss = epoch_loss / len(train_loader)

        # 验证阶段
        model.eval()
        val_dice = 0.0
        with torch.no_grad():
            for val_batch in val_loader:
                val_inputs = val_batch["image"].to(device)
                val_labels = val_batch["label"].to(device)
                # 预测
                val_outputs = model(val_inputs)
                val_outputs = (val_outputs >= 0.5).float()
                # visualize_orthogonal_views(val_batch, val_outputs)
                # 计算Dice系数
                dice_metric(y_pred=val_outputs, y=val_labels)
                asd_metric(y_pred=val_outputs, y=val_labels)

            # 汇总指标
            val_dice = dice_metric.aggregate().item()
            val_asd = asd_metric.aggregate().item()
            dice_metric.reset()
            asd_metric.reset() 

        # 保存最佳模型
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), 'result_' + population + '_' + model_name + str(num_epochs) +'.pth')

        with open('result_' + population + '_' + model_name + str(num_epochs) +'.txt', 'a') as f:
            f.write(f"Train Loss({epoch}): {avg_train_loss:.4f}\n")
            f.write(f"Val Dice({epoch}) : {val_dice:.4f}\n")
            f.write(f"Val ASD({epoch}) : {val_asd:.4f}\n")
            end_time = time.time()
            elapsed_time = end_time - start_time
            f.write(f"Elapsed time: {elapsed_time/60:.2f} minutes")
        # 打印进度
        print(f"Epoch {epoch + 1} | Train Loss: {avg_train_loss:.4f} | Val Dice: {val_dice:.4f} | Val AASD: {val_asd:.4f}")

        


if __name__ == "__main__":
    # norm old
    population = 'old'
    model_name = 'unet'
    train(population, model_name, 100)