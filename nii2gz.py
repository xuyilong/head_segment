import nibabel as nib
import os


def convert_with_nibabel(input_dir, output_dir=None):
    if output_dir is None:
        output_dir = input_dir

    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(input_dir):
        if filename.endswith('.nii'):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename + '.gz')

            # 读取和保存
            img = nib.load(input_path)
            nib.save(img, output_path)
            print(f"Converted: {filename} -> {filename}.gz")


# 使用示例
input_directory = r"D:\data\DLdata\sMRI&surface\sMRI\SLIM114"
output_dir = r"D:\data\DLdata\segment_data\SLIM114_gz"
convert_with_nibabel(input_directory, output_dir)