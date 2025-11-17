import numpy as np
import nibabel as nib
from skimage import measure
import trimesh
import os
from pathlib import Path
from tqdm import tqdm  # 进度条库，可选


def load_nifti(file_path):
    """加载 .nii.gz 文件"""
    nii = nib.load(file_path)
    data = nii.get_fdata()
    affine = nii.affine
    spacing = np.array(nii.header.get_zooms()[:3])
    return data, affine, spacing


def pad_volume(volume, pad_width=2):
    """对体数据进行填充"""
    return np.pad(volume, pad_width=pad_width, mode='constant', constant_values=0)


def marching_cubes_reconstruction(volume, spacing=(1.0, 1.0, 1.0), level=0.5):
    """使用 Marching Cubes 重建"""
    verts, faces, normals, values = measure.marching_cubes(
        volume, 
        level=level,
        spacing=spacing,
        allow_degenerate=False
    )
    return verts, faces, normals


def create_watertight_mesh(verts, faces):
    """创建水密网格并自动修正法线方向"""
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    
    print(f"  初始体积: {mesh.volume:.2f}")
    
    # 自动修正负体积
    if mesh.volume < 0:
        print("  ⚠️  检测到负体积，反转面片顺序...")
        mesh.faces = np.fliplr(mesh.faces)
        mesh.fix_normals()
        print(f"  ✓ 修正后体积: {mesh.volume:.2f}")
    
    # 修复网格
    if not mesh.is_watertight:
        print(f"  修复网格...")
        mesh.fill_holes()
        mesh.merge_vertices()
        mesh.remove_duplicate_faces()
        mesh.remove_degenerate_faces()
        mesh.remove_unreferenced_vertices()
        mesh.fix_normals()
        
        # 再次检查体积
        if mesh.volume < 0:
            mesh.faces = np.fliplr(mesh.faces)
        
        if mesh.is_watertight:
            print("  ✓ 网格已修复为水密")
    
    return mesh


def laplacian_smooth(mesh, iterations=10, lamb=0.5):
    """拉普拉斯平滑"""
    vertices = mesh.vertices.copy()
    faces = mesh.faces
    
    for _ in range(iterations):
        vertex_neighbors = [set() for _ in range(len(vertices))]
        for face in faces:
            for i in range(3):
                vertex_neighbors[face[i]].add(face[(i+1)%3])
                vertex_neighbors[face[i]].add(face[(i+2)%3])
        
        new_vertices = vertices.copy()
        for i, neighbors in enumerate(vertex_neighbors):
            if len(neighbors) > 0:
                neighbor_positions = vertices[list(neighbors)]
                laplacian = neighbor_positions.mean(axis=0) - vertices[i]
                new_vertices[i] = vertices[i] + lamb * laplacian
        
        vertices = new_vertices
    
    smoothed_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    return smoothed_mesh


def process_single_file(input_path, output_path, pad_width=2, 
                       smooth_iterations=10, smooth_lambda=0.5):
    """处理单个 .nii.gz 文件"""
    try:
        # 1. 加载数据
        volume, affine, spacing = load_nifti(input_path)
        print(f"  体数据形状: {volume.shape}, 体素间距: {spacing}")
        
        # 2. 二值化
        volume = (volume > 0).astype(np.uint8)
        voxel_count = np.sum(volume)
        print(f"  前景体素数: {voxel_count}")
        
        if voxel_count == 0:
            print(f"  ⚠️  警告: 没有前景体素，跳过此文件")
            return None
        
        # 3. 填充边界
        padded_volume = pad_volume(volume, pad_width=pad_width)
        
        # 4. Marching Cubes 重建
        print(f"  执行 Marching Cubes 重建...")
        verts, faces, normals = marching_cubes_reconstruction(
            padded_volume, 
            spacing=spacing,
            level=0.5
        )
        print(f"  生成: {len(verts)} 个顶点, {len(faces)} 个面片")
        
        # 调整顶点位置
        verts = verts - pad_width * spacing
        
        # 5. 创建水密网格
        print(f"  创建水密网格...")
        mesh = create_watertight_mesh(verts, faces)
        
        # 6. 拉普拉斯平滑
        print(f"  应用拉普拉斯平滑 (迭代{smooth_iterations}次)...")
        smoothed_mesh = laplacian_smooth(mesh, iterations=smooth_iterations, lamb=smooth_lambda)
        
        # 7. 保存
        smoothed_mesh.export(output_path)
        
        # 8. 统计
        print(f"  最终统计:")
        print(f"    - 顶点数: {len(smoothed_mesh.vertices)}")
        print(f"    - 面片数: {len(smoothed_mesh.faces)}")
        print(f"    - 水密性: {smoothed_mesh.is_watertight}")
        print(f"    - 体积: {abs(smoothed_mesh.volume):.2f} mm³")
        print(f"    - 表面积: {smoothed_mesh.area:.2f} mm²")
        print(f"  ✓ 保存到: {output_path}")
        
        return smoothed_mesh
        
    except Exception as e:
        print(f"  ❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def batch_process_folder(input_folder, output_folder, 
                        file_extension='.nii.gz',
                        output_format='.obj',
                        pad_width=2,
                        smooth_iterations=10,
                        smooth_lambda=0.5,
                        use_progress_bar=True):
    """
    批量处理文件夹中的所有 .nii.gz 文件
    
    参数:
        input_folder: 输入文件夹路径
        output_folder: 输出文件夹路径
        file_extension: 输入文件扩展名 (默认 '.nii.gz')
        output_format: 输出格式 ('.obj', '.stl', '.ply', '.off' 等)
        pad_width: 边界填充宽度
        smooth_iterations: 平滑迭代次数
        smooth_lambda: 平滑系数 (0-1)
        use_progress_bar: 是否使用进度条 (需要安装 tqdm)
    """
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    # 获取所有文件
    input_path = Path(input_folder)
    
    # 支持多种扩展名匹配
    if file_extension == '.nii.gz':
        nifti_files = list(input_path.glob('*.nii.gz'))
    else:
        nifti_files = list(input_path.glob(f'*{file_extension}'))
    
    if len(nifti_files) == 0:
        print(f"❌ 在 {input_folder} 中没有找到 {file_extension} 文件")
        return
    
    print(f"\n{'='*70}")
    print(f"批量处理开始")
    print(f"{'='*70}")
    print(f"输入文件夹: {input_folder}")
    print(f"输出文件夹: {output_folder}")
    print(f"找到 {len(nifti_files)} 个文件")
    print(f"输出格式: {output_format}")
    print(f"参数设置: pad_width={pad_width}, smooth_iterations={smooth_iterations}, smooth_lambda={smooth_lambda}")
    print(f"{'='*70}\n")
    
    # 统计信息
    success_count = 0
    failed_count = 0
    failed_files = []
    
    # 选择是否使用进度条
    if use_progress_bar:
        try:
            from tqdm import tqdm
            file_iterator = tqdm(nifti_files, desc="处理进度", unit="文件")
        except ImportError:
            print("未安装 tqdm，使用普通输出模式")
            file_iterator = nifti_files
            use_progress_bar = False
    else:
        file_iterator = nifti_files
    
    # 处理每个文件
    for i, file_path in enumerate(file_iterator, 1):
        if not use_progress_bar:
            print(f"\n[{i}/{len(nifti_files)}] 处理: {file_path.name}")
            print("-" * 70)
        else:
            file_iterator.set_description(f"处理: {file_path.name[:30]}...")
        
        # 生成输出文件名
        # 处理 .nii.gz 这种双扩展名的情况
        if file_path.name.endswith('.nii.gz'):
            base_name = file_path.name[:-7]  # 去掉 .nii.gz
        else:
            base_name = file_path.stem
        
        output_filename = base_name + output_format
        output_path = os.path.join(output_folder, output_filename)
        
        # 处理文件
        result = process_single_file(
            str(file_path),
            output_path,
            pad_width=pad_width,
            smooth_iterations=smooth_iterations,
            smooth_lambda=smooth_lambda
        )
        
        if result is not None:
            success_count += 1
        else:
            failed_count += 1
            failed_files.append(file_path.name)
        
        if not use_progress_bar:
            print("-" * 70)
    
    # 最终报告
    print(f"\n{'='*70}")
    print(f"批量处理完成！")
    print(f"{'='*70}")
    print(f"总文件数: {len(nifti_files)}")
    print(f"✓ 成功: {success_count}")
    print(f"❌ 失败: {failed_count}")
    
    if failed_files:
        print(f"\n失败的文件列表:")
        for fname in failed_files:
            print(f"  - {fname}")
    
    print(f"\n所有结果已保存到: {output_folder}")
    print(f"{'='*70}\n")


def process_with_different_settings(input_folder, output_folder):
    """
    使用不同参数设置进行批量处理的示例
    """
    settings = [
        {
            'name': 'low_smooth',
            'smooth_iterations': 5,
            'smooth_lambda': 0.3,
        },
        {
            'name': 'medium_smooth',
            'smooth_iterations': 10,
            'smooth_lambda': 0.5,
        },
        {
            'name': 'high_smooth',
            'smooth_iterations': 20,
            'smooth_lambda': 0.7,
        }
    ]
    
    for setting in settings:
        output_subfolder = os.path.join(output_folder, setting['name'])
        print(f"\n处理设置: {setting['name']}")
        
        batch_process_folder(
            input_folder=input_folder,
            output_folder=output_subfolder,
            smooth_iterations=setting['smooth_iterations'],
            smooth_lambda=setting['smooth_lambda']
        )


# ============================================================================
# 主程序入口
# ============================================================================

if __name__ == "__main__":
    # 方式1: 简单批量处理
    batch_process_folder(
        input_folder=r"D:\Project\PYProject\dataset\headreco_masks\test_mesh",      # 修改为你的输入文件夹路径
        output_folder=r"D:\Project\PYProject\dataset\headreco_masks\out_mesh",    # 修改为你的输出文件夹路径
        file_extension='.nii.gz',                      # 文件扩展名
        output_format='.stl',                          # 输出格式: .obj, .stl, .ply 等
        pad_width=2,                                   # 边界填充
        smooth_iterations=20,                          # 平滑迭代次数
        smooth_lambda=0.5,                            # 平滑强度
        use_progress_bar=True                         # 是否使用进度条
    )
    
    # 方式2: 使用不同参数设置处理（可选）
    # process_with_different_settings(
    #     input_folder="path/to/your/input/folder",
    #     output_folder="path/to/your/output/folder"
    # )
    
    # 方式3: 处理单个文件（调试用）
    # process_single_file(
    #     input_path="path/to/single/file.nii.gz",
    #     output_path="path/to/output/mesh.obj",
    #     pad_width=2,
    #     smooth_iterations=10,
    #     smooth_lambda=0.5
    # )