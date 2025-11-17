import sys
import numpy as np
import nibabel as nib
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QSlider, QLabel, QPushButton, QFileDialog,
                               QCheckBox, QDoubleSpinBox, QGroupBox, QGridLayout)
from PySide6.QtCore import Qt
import pyqtgraph as pg
from monai.transforms import Orientationd, Orientation


class BrainSliceViewer(QMainWindow):
    def __init__(self):
        super().__init__()

        # 初始化变量
        self.volume_data = None
        self.mask_data = None
        self.shape = None
        self.affine = None
        self.header = None
        self.show_mask = True
        self.mask_opacity = 0.5

        # 设置PyQtGraph的颜色映射
        pg.setConfigOptions(imageAxisOrder='row-major')

        # 设置界面标题和大小
        self.setWindowTitle("脑部医学影像切片查看器 - NIfTI查看器")
        self.resize(1200, 800)

        # 创建中央窗口部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 创建主布局
        main_layout = QVBoxLayout(central_widget)

        # 创建文件加载区域
        file_group = QGroupBox("数据加载")
        file_layout = QGridLayout()
        file_group.setLayout(file_layout)

        # 结构像加载按钮
        load_struct_button = QPushButton("加载结构像(.nii/.nii.gz)")
        load_struct_button.clicked.connect(self.load_structure_file)
        file_layout.addWidget(load_struct_button, 0, 0)

        # Mask加载按钮
        load_mask_button = QPushButton("加载Mask文件(.nii/.nii.gz)")
        load_mask_button.clicked.connect(self.load_mask_file)
        file_layout.addWidget(load_mask_button, 0, 1)

        # 状态提示
        self.status_label = QLabel("请加载结构像和Mask文件开始使用")
        self.status_label.setAlignment(Qt.AlignCenter)
        file_layout.addWidget(self.status_label, 1, 0, 1, 2)

        main_layout.addWidget(file_group)

        # 创建内容布局
        content_layout = QHBoxLayout()
        main_layout.addLayout(content_layout)

        # 创建控制面板
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)

        # Mask显示控制
        mask_control_group = QGroupBox("Mask显示控制")
        mask_control_layout = QVBoxLayout()

        # Mask显示切换
        self.show_mask_checkbox = QCheckBox("显示Mask")
        self.show_mask_checkbox.setChecked(self.show_mask)
        self.show_mask_checkbox.stateChanged.connect(self.toggle_mask_display)
        mask_control_layout.addWidget(self.show_mask_checkbox)

        # Mask透明度控制
        opacity_layout = QHBoxLayout()
        opacity_layout.addWidget(QLabel("透明度:"))
        self.opacity_spinbox = QDoubleSpinBox()
        self.opacity_spinbox.setRange(0.0, 1.0)
        self.opacity_spinbox.setSingleStep(0.1)
        self.opacity_spinbox.setValue(self.mask_opacity)
        self.opacity_spinbox.valueChanged.connect(self.change_mask_opacity)
        opacity_layout.addWidget(self.opacity_spinbox)
        mask_control_layout.addLayout(opacity_layout)

        mask_control_group.setLayout(mask_control_layout)
        control_layout.addWidget(mask_control_group)

        # 创建三个滑动条，分别对应x、y、z轴
        sliders_group = QGroupBox("切片控制")
        sliders_layout = QVBoxLayout()

        self.sliders = []
        self.slice_labels = []

        axis_names = ['X轴', 'Y轴', 'Z轴']

        for i in range(3):
            slider_layout = QVBoxLayout()

            # 创建轴标签
            axis_label = QLabel(axis_names[i])
            axis_label.setAlignment(Qt.AlignCenter)
            slider_layout.addWidget(axis_label)

            # 创建滑动条
            slider = QSlider(Qt.Horizontal)
            slider.setMinimum(0)
            slider.setMaximum(100)  # 初始设置为100，加载数据后会更新
            slider.setValue(50)
            slider.setTickPosition(QSlider.TicksBelow)
            slider.setTickInterval(10)
            slider.valueChanged.connect(self.update_view)
            self.sliders.append(slider)
            slider_layout.addWidget(slider)

            # 创建切片位置标签
            slice_label = QLabel(f"切片: {slider.value()} / 100")
            slice_label.setAlignment(Qt.AlignCenter)
            self.slice_labels.append(slice_label)
            slider_layout.addWidget(slice_label)

            sliders_layout.addLayout(slider_layout)

        sliders_group.setLayout(sliders_layout)
        control_layout.addWidget(sliders_group)

        # 添加控制面板到内容布局
        content_layout.addWidget(control_panel, 1)

        # 创建PyQtGraph可视化布局
        viz_layout = QVBoxLayout()

        # 创建三个PyQtGraph ImageView
        self.image_views = []
        view_labels = ["矢状面 (YZ)", "冠状面 (XZ)", "横断面 (XY)"]

        for i in range(3):
            label = QLabel(view_labels[i])
            label.setAlignment(Qt.AlignCenter)
            viz_layout.addWidget(label)

            # 创建ImageView，禁用时间轴和直方图
            image_view = pg.ImageView(view=pg.PlotItem())
            image_view.ui.histogram.hide()
            image_view.ui.roiBtn.hide()
            image_view.ui.menuBtn.hide()
            self.image_views.append(image_view)
            viz_layout.addWidget(image_view)

        # 添加可视化布局到内容布局
        viz_widget = QWidget()
        viz_widget.setLayout(viz_layout)
        content_layout.addWidget(viz_widget, 3)

    def load_structure_file(self):
        """加载结构像NIfTI文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择结构像NIfTI文件", "", "NIfTI files (*.nii *.nii.gz)"
        )

        if file_path:
            try:
                # 使用nibabel加载NIfTI文件
                nifti_img = nib.load(file_path)
                self.volume_data = nifti_img.get_fdata()
                self.shape = self.volume_data.shape
                self.affine = nifti_img.affine
                self.header = nifti_img.header

                # 归一化数据以便更好地显示
                data_min = np.min(self.volume_data)
                data_max = np.max(self.volume_data)
                if data_max > data_min:
                    self.normalized_data = (self.volume_data - data_min) / (data_max - data_min)
                else:
                    self.normalized_data = self.volume_data

                # 更新滑动条范围
                for i in range(3):
                    if i < len(self.shape):
                        self.sliders[i].setMaximum(self.shape[i] - 1)
                        self.sliders[i].setValue(self.shape[i] // 2)
                        self.sliders[i].setTickInterval(max(1, self.shape[i] // 10))
                        self.slice_labels[i].setText(f"切片: {self.sliders[i].value()} / {self.shape[i] - 1}")
                    else:
                        # 处理维度少于3的情况
                        self.sliders[i].setEnabled(False)
                        self.slice_labels[i].setText("不可用")

                # 更新状态
                file_name = file_path.split("/")[-1]
                self.status_label.setText(f"已加载结构像: {file_name}, 尺寸: {self.shape}")

                # 更新视图
                self.update_view()
            except Exception as e:
                self.status_label.setText(f"加载结构像失败: {str(e)}")

    def load_mask_file(self):
        """加载Mask NIfTI文件"""
        if self.volume_data is None:
            self.status_label.setText("请先加载结构像数据")
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择Mask NIfTI文件", "", "NIfTI files (*.nii *.nii.gz)"
        )

        if file_path:
            try:
                # 使用nibabel加载NIfTI文件
                nifti_img = nib.load(file_path)
                self.mask_data = nifti_img.get_fdata()
                # 检查mask尺寸是否与结构像匹配
                if self.mask_data.shape != self.shape:
                    raise ValueError(f"Mask尺寸 {self.mask_data.shape} 与结构像尺寸 {self.shape} 不匹配")

                # 将mask数据二值化，确保是0或1
                self.mask_data = (self.mask_data > 0).astype(np.float32)

                # 更新状态
                file_name = file_path.split("/")[-1]
                self.status_label.setText(f"已加载结构像和Mask，Mask: {file_name}")

                # 更新视图
                self.update_view()
            except Exception as e:
                self.status_label.setText(f"加载Mask失败: {str(e)}")

    def toggle_mask_display(self):
        """切换Mask显示状态"""
        self.show_mask = self.show_mask_checkbox.isChecked()
        self.update_view()

    def change_mask_opacity(self):
        """改变Mask透明度"""
        self.mask_opacity = self.opacity_spinbox.value()
        self.update_view()

    def update_view(self):
        """更新三个视图的切片"""
        if self.volume_data is None:
            return

        # 更新切片位置标签
        for i in range(3):
            if i < len(self.shape):
                self.slice_labels[i].setText(f"切片: {self.sliders[i].value()} / {self.shape[i] - 1}")

        # 获取当前的切片索引
        indices = [min(slider.value(), self.shape[i] - 1) if i < len(self.shape) else 0
                   for i, slider in enumerate(self.sliders)]
        x_idx, y_idx, z_idx = indices

        # 处理3D数据
        if len(self.shape) >= 3:
            # 准备三个方向的切片数据
            sagittal_slice = self.normalized_data[x_idx, :, :]
            coronal_slice = self.normalized_data[:, y_idx, :]
            axial_slice = self.normalized_data[:, :, z_idx]

            # 如果有mask数据并且需要显示
            if self.mask_data is not None and self.show_mask:
                # 准备mask切片
                sagittal_mask = self.mask_data[x_idx, :, :]
                coronal_mask = self.mask_data[:, y_idx, :]
                axial_mask = self.mask_data[:, :, z_idx]

                # 叠加mask到每个切片上（创建RGB图像）
                sagittal_rgb = self.overlay_mask(sagittal_slice, sagittal_mask)
                coronal_rgb = self.overlay_mask(coronal_slice, coronal_mask)
                axial_rgb = self.overlay_mask(axial_slice, axial_mask)

                # 显示RGB图像
                self.image_views[0].setImage(sagittal_rgb, levels=None)
                self.image_views[1].setImage(coronal_rgb, levels=None)
                self.image_views[2].setImage(axial_rgb, levels=None)
            else:
                # 没有mask或不显示mask时，显示灰度图像
                self.image_views[0].setImage(sagittal_slice.T, autoLevels=False, levels=(0, 1))
                self.image_views[1].setImage(coronal_slice.T, autoLevels=False, levels=(0, 1))
                self.image_views[2].setImage(axial_slice.T, autoLevels=False, levels=(0, 1))

        # 处理2D数据
        elif len(self.shape) == 2:
            # 显示2D图像
            if self.mask_data is not None and self.show_mask:
                # 创建RGB图像并叠加mask
                rgb_image = self.overlay_mask(self.normalized_data, self.mask_data)
                self.image_views[0].setImage(rgb_image, levels=None)
            else:
                self.image_views[0].setImage(self.normalized_data.T, autoLevels=False, levels=(0, 1))

            # 在其他视图显示提示信息
            for i in range(1, 3):
                self.image_views[i].clear()
                self.image_views[i].getView().addText("2D图像 - 无此视图", color='w')

    def overlay_mask(self, slice_data, mask_slice):
        """
        将mask以半透明红色叠加到灰度图像上
        返回RGB图像
        """
        # 创建RGB图像（灰度转为RGB）
        rgb_image = np.zeros((slice_data.shape[1], slice_data.shape[0], 3), dtype=np.float32)

        # 对每个通道都填充灰度值
        for c in range(3):
            rgb_image[:, :, c] = slice_data.T

        # 叠加红色mask（只在红色通道增强，同时降低绿色和蓝色通道）
        if mask_slice.any():  # 如果mask中有非零值
            mask_t = mask_slice.T

            # 在mask区域，红色通道保持高亮
            rgb_image[:, :, 0] = np.where(mask_t > 0,
                                          rgb_image[:, :, 0] * (1 - self.mask_opacity) + self.mask_opacity,
                                          rgb_image[:, :, 0])

            # 在mask区域，降低绿色和蓝色通道的亮度，增强红色效果
            for c in range(1, 3):  # 绿色和蓝色通道
                rgb_image[:, :, c] = np.where(mask_t > 0,
                                              rgb_image[:, :, c] * (1 - self.mask_opacity),
                                              rgb_image[:, :, c])

        return rgb_image


def main():
    # 初始化PyQtGraph
    pg.setConfigOption('background', 'k')  # 黑色背景
    pg.setConfigOption('foreground', 'w')  # 白色前景

    # 启动应用
    app = QApplication(sys.argv)
    window = BrainSliceViewer()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()