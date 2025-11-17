from skimage.measure import marching_cubes
import numpy as np
import pyvista as pv
import nibabel as nib

def view_mesh(nii_path):
    img = nib.load(nii_path)
    data = img.get_fdata()
    vertices, faces, normals, _ = marching_cubes(data, level=0.5)
    prefix = np.full((faces.shape[0], 1), 3, dtype=np.int32)
    faces_for_pyvista = np.hstack([prefix, faces])
    mesh = pv.PolyData(vertices, faces_for_pyvista)
    mesh.smooth(n_iter=20, relaxation_factor=0.01)
    largest = mesh.connectivity('largest')
    largest.plot(color="lightblue")


def save_mesh():
    img = nib.load(nii_path)

if __name__ == '__main__':
    nii_path = 'D:/data/DLdata/segment_data/norm_segment/'
    nii_name = '12008'
    nii_path = nii_path + nii_name + '_final_contr.nii.gz'
    view_mesh(nii_path)