
import torch
from matplotlib import pyplot as plt
from monai.data import Dataset, DataLoader
from monai.transforms import Resized, Orientationd, SpatialCropd

from model import get_model_unet, get_model_unetr, get_model_deeplab
from data_pre import get_trans


import nibabel as nib


def save_nii(population, subject_num, model_name, pth_dir):
    if model_name == 'unet':
        model, _, _, _, _ = get_model_unet()
    elif model_name == 'unetr':
        model, _, _, _ = get_model_unetr()
    elif model_name == 'deeplab':
        model, _, _, _ = get_model_deeplab()
    else:
        print('No model named {}'.format(model_name))
        return
    model.load_state_dict(torch.load(pth_dir))

    data_dir = "./data/"
    if population == 'norm':
        gz_dir = data_dir + 'image/norm/'
        seg_dir = data_dir + 'mask/norm/'
    else:
        gz_dir = data_dir + 'image/old/'
        seg_dir = data_dir + 'mask/old/'


    data_dicts = [{"image": gz_dir+ str(subject_num) +'.nii.gz',
                   "label": seg_dir + str(subject_num) +'.nii.gz'},
                  ]
    nii_img = nib.load(gz_dir + str(subject_num) +'.nii.gz')
    nii_shape = nii_img.get_fdata().shape
    orientation = nib.aff2axcodes(nii_img.affine)
    preprocess_transforms = get_trans()
    dataset = Dataset(data=data_dicts, transform=preprocess_transforms)

    data_loader = DataLoader(dataset, batch_size=1, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for sample in data_loader:
        with torch.no_grad():
            pred = model(sample["image"].to(device))
        pred = (pred >= 0.5).float()
        pp = {'image': sample["image"][0],'label': sample["label"][0],  'pred': pred[0]}
        origin_size = SpatialCropd(
            keys=['image', 'label', 'pred'],
            roi_center=[127, 127, 127],
            roi_size=nii_shape,
        )
        # rotate = Orientationd(
        #     keys=["image", "label"],
        #     axcodes="PSR"
        # )
        p = origin_size(pp)
        # p = rotate(ppp)
        ss = p['pred'].cpu().numpy().squeeze()
        new_img = nib.Nifti1Image(ss, nii_img.affine, nii_img.header)
        nib.save(new_img, str(subject_num) +'_norm_unet_100.nii.gz')


if __name__ == '__main__':
    # name_list = ['84', '85', '86', '87', '88', '89', '92', '93', '94', '96', '97', '98', '99', '100']
    name_list = ['108000']
    population = 'old'
    model_name = 'unet'
    pth_dir = 'outputs/result_old_unet100.pth'
    for subject_num in name_list:
        save_nii(population, subject_num, model_name, pth_dir)