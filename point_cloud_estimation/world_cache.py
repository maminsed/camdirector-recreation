import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_camera_intrinsics(local_points:torch.Tensor,mask:torch.Tensor):
    # local_points: S,H,W,3
    # mask: S,H,W
    # N = S*H*W after filtering
    #
    # fit a line to find camera intrinsics for a short interval. 
    #    You can also just pass one tensor through if you want.
    S,H,W,_ = local_points.shape
    local_points = local_points[mask] # N,3
    x_over_z = local_points[...,0] / local_points[...,2]
    y_over_z = local_points[...,1] / local_points[...,2]

    # local_points[s,v,u] = (s,X,Y,Z)
    v,u = torch.meshgrid(
        torch.arange(H,device=DEVICE),
        torch.arange(W,device=DEVICE),
        indexing="ij"
    ) # W,H
    v = v.unsqueeze(0).expand((S,-1,-1))[mask].to(dtype=local_points.dtype) # N,
    u = u.unsqueeze(0).expand((S,-1,-1))[mask].to(dtype=local_points.dtype) # N,

    A = torch.stack([x_over_z,torch.ones_like(x_over_z)],dim=1) # N,2
    f_x, c_x = torch.linalg.lstsq(A,u).solution.squeeze()

    A = torch.stack([y_over_z,torch.ones_like(y_over_z)],dim=1) # N,2
    f_y, c_y = torch.linalg.lstsq(A,v).solution.squeeze()

    return torch.tensor([[f_x,0,c_x],[0,f_y,c_y],[0,0,1]],device=DEVICE)

class WorldCache:
    def __init__(self,prediction:dict[str,torch.Tensor],images:torch.Tensor,confidence_threshold=0.6,dynamic_threshold=0.4):
        # Getting rid of the batch dimension
        self.local_points = prediction['local_points'][0] # S,H,W,3
        self.camera_poses = prediction['camera_poses'][0] # S,H,W,4,4
        self.colors = images[0] # S,H,W,3
        self.scale = prediction['metric_scale'][0] # 1,


        self.confidence_mask = prediction['confidence'][0] > confidence_threshold
        self.dynamic_mask = prediction['dynamic_mask'][0] < dynamic_threshold
        self.confidence_threshold = confidence_threshold
        self.seq_len,self.H,self.W,_ = self.local_points.shape

        self.camera_intrinsics = get_camera_intrinsics(self.local_points,self.confidence_mask)
        self.cache_pos = self.local_points.new_empty((0,3)) # N,3
        self.cache_color = self.colors.new_empty((0,3)) # N,3


    def create_initial_cache(self,indices:torch.Tensor):
        # Create a world cache of the static frames in indices
        self.cache_pos = self.local_points.new_empty((0,3))
        self.cache_color = self.colors.new_empty((0,3))
        for idx in indices:
            available_mask = True
            R_p,t_p = self.camera_poses[idx,:3,:3], self.camera_poses[idx,:3,3]        
            if self.cache_pos.shape[0]:
                # turning the current cache into the camera view of the current scene.
                current_camera = ((self.cache_pos / self.scale) - t_p) @ R_p
                z_mask = current_camera[:,2] > 0
                current_camera = current_camera[z_mask]


                depths = current_camera[:,2:3]
                trans_mat = current_camera[:,:2] / depths
                trans_mat = torch.concatenate([trans_mat,torch.ones_like(depths)],dim=1) # N,3
                trans_mat = (trans_mat @ self.camera_intrinsics.T).round()

                # filtering points outside image
                in_bound = (
                    (trans_mat[...,1] >= 0) & 
                    (trans_mat[...,1] < self.H) & 
                    (trans_mat[...,0] >= 0) & 
                    (trans_mat[...,0] < self.W)
                )
                trans_mat = trans_mat[in_bound].long()

                available_mask = torch.ones((self.H,self.W),device=DEVICE,dtype=torch.bool)
                available_mask[trans_mat[...,1],trans_mat[...,0]] = False
            
            cur_mask = self.confidence_mask[idx] & self.dynamic_mask[idx] & available_mask
            
            global_points = self.scale * (self.local_points[idx][cur_mask] @ R_p.T + t_p[None,:]) # M,3
            colors = self.colors[idx][cur_mask]

            self.cache_pos = torch.concatenate([self.cache_pos,global_points],dim=0)
            self.cache_color = torch.concatenate([self.cache_color,colors],dim=0)
