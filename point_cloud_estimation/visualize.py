import torch
# from pi4 import Pi4
from pi4.io import load_images
# from pi4.visualization import save_visualization
# import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pickle

def local_to_global(local_points:np.ndarray,camera_poses:np.ndarray,scales:np.ndarray):
    # local_points: S,H,W,D
    # camera_poses: S,4,4
    R_p,t_p = camera_poses[:,:3,:3], camera_poses[:,:3,3]
    return scales * (np.einsum("shwd,sdx->shwx",local_points, R_p.transpose((0,2,1))) + t_p[:,None,None,:])


frames, metadata  = load_images(
    "point_cloud_estimation/figure_skating.mp4", stride=1, max_frames=10, max_size=512
)

images = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2)
images = images.float().div(255).unsqueeze(0).cuda()
images = images.cpu().numpy()

with open("point_cloud_estimation/draft.pkl","rb") as f:
    prediction = pickle.load(f)

frame:np.ndarray = local_to_global(
    prediction['local_points'][0,:4],
    prediction['camera_poses'][0,:4],
    prediction['metric_scale'][0]
).reshape((-1,3)) # S*H*W,3
img: np.ndarray = images[0,:4].transpose(0,2,3,1).reshape((-1,3)) # S*H*W,3
dynamic_values: np.ndarray = prediction['dynamic_mask'][0,:4].reshape((-1,)) # S*H*W

dynamic_mask: np.ndarray = dynamic_values <= 0.1


# dynamic_colors = np.repeat(dynamic_values[dynamic_mask].reshape((-1,1)),3,axis=1) / 0.2
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(frame[dynamic_mask])
pcd.colors = o3d.utility.Vector3dVector(img[dynamic_mask])

o3d.visualization.draw_geometries([pcd])
