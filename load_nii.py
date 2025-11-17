import nibabel as nib
# img = nib.load("D:/data/DLdata/segment_data/mri_gz/12008.nii.gz")
img = nib.load("test_12008_new_2.nii.gz")
header = img.header
affine = img.affine
orientation = nib.aff2axcodes(affine)
print(header, affine, orientation)