import os
import re
from pathlib import Path

def rename_files(folder_path):
    """
    将文件夹中的 *_final_contr.nii.gz 文件重命名为 *_skin.nii.gz
    其中 * 代表数字
    """
    # 转换为Path对象
    folder = Path(folder_path)
    
    # 检查文件夹是否存在
    if not folder.exists():
        print(f"错误: 文件夹 '{folder_path}' 不存在")
        return
    
    # 查找所有匹配 *_final_contr.nii.gz 的文件
    pattern = re.compile(r'^(\d+)_final_contr\.nii\.gz$')
    
    renamed_count = 0
    
    # 遍历文件夹中的所有文件
    for file in folder.iterdir():
        if file.is_file():
            match = pattern.match(file.name)
            if match:
                # 提取数字部分
                number = match.group(1)
                # 构建新文件名
                new_name = f"{number}_skin.nii.gz"
                new_path = folder / new_name
                
                # 检查目标文件是否已存在
                if new_path.exists():
                    print(f"警告: '{new_name}' 已存在，跳过重命名 '{file.name}'")
                    continue
                
                # 重命名文件
                file.rename(new_path)
                print(f"重命名: {file.name} -> {new_name}")
                renamed_count += 1
    
    print(f"\n完成! 共重命名了 {renamed_count} 个文件")

if __name__ == "__main__":
    # 设置你的文件夹路径
    folder_path = "D:\Project\PYProject\dataset\headreco_masks\Aging"  # 请替换为实际路径
    
    # 执行重命名
    rename_files(folder_path)