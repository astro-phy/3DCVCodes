#!/usr/bin/env python3
"""
Minimal Gaussian Splatting renderer using gsplat.
Loads PLY and cameras.json, renders images.
"""

import json
import numpy as np
import torch
from pathlib import Path
from plyfile import PlyData
from PIL import Image
from gsplat import rasterization


def load_ply(ply_path: str, device: str):
    """Load Gaussian parameters from PLY file."""
    ply_data = PlyData.read(ply_path)
    vertex = ply_data['vertex'].data
    
    # means: [N, 3]
    means = torch.tensor(
        np.vstack([vertex['x'], vertex['y'], vertex['z']]).T,
        dtype=torch.float32,
        device=device
    )
    
    # quats: [N, 4]
    quats = torch.tensor(
        np.vstack([vertex['rot_0'], vertex['rot_1'], vertex['rot_2'], vertex['rot_3']]).T,
        dtype=torch.float32,
        device=device
    )
    
    # scales: [N, 3] - stored in log space, need to exp()
    scales = torch.tensor(
        np.vstack([vertex['scale_0'], vertex['scale_1'], vertex['scale_2']]).T,
        dtype=torch.float32,
        device=device
    )
    scales = torch.exp(scales)  # Convert from log space to actual scale
    
    # opacities: [N] - stored as logit, need sigmoid activation
    opacities = torch.tensor(
        vertex['opacity'],
        dtype=torch.float32,
        device=device
    )
    opacities = torch.sigmoid(opacities)  # Convert from logit to [0, 1]
    
    # Load SH coefficients for proper view-dependent rendering
    # Collect all f_rest_* fields
    sh_fields = sorted([name for name in vertex.dtype.names if name.startswith('f_rest_')])
    
    # Always use DC component with sigmoid - it's the base color
    dc = np.vstack([vertex['f_dc_0'], vertex['f_dc_1'], vertex['f_dc_2']]).T  # [N, 3]
    dc_sigmoid = 1.0 / (1.0 + np.exp(-dc))  # Sigmoid activation to get [0, 1]
    
    if sh_fields:
        # Has rest of SH coefficients - use full SH rendering
        num_sh_coeffs = len(sh_fields) // 3 + 1  # +1 for DC
        sh_coeffs = np.zeros((len(vertex), 3, num_sh_coeffs), dtype=np.float32)
        
        # Load DC (f_dc_0, f_dc_1, f_dc_2)
        for c in range(3):
            field = f'f_dc_{c}'
            if field in vertex.dtype.names:
                sh_coeffs[:, c, 0] = vertex[field]
        
        # Load rest
        for i, field in enumerate(sh_fields):
            channel = i % 3
            coeff_idx = (i // 3) + 1
            if coeff_idx < num_sh_coeffs:
                sh_coeffs[:, channel, coeff_idx] = vertex[field]
        
        # Permute to [N, K, 3] format expected by gsplat
        sh_coeffs = np.transpose(sh_coeffs, (0, 2, 1))  # [N, 3, K] -> [N, K, 3]
        colors = torch.tensor(sh_coeffs, dtype=torch.float32, device=device)
        sh_degree = 3
        print(f"Using SH coefficients, shape: {colors.shape}, sh_degree: {sh_degree}")
        print(f"  DC range: min={dc.min():.4f}, max={dc.max():.4f}")
        print(f"  DC+sigmoid range: min={dc_sigmoid.min():.4f}, max={dc_sigmoid.max():.4f}")
    else:
        # No SH fields - use DC with sigmoid
        colors = torch.tensor(dc_sigmoid, dtype=torch.float32, device=device)
        sh_degree = None
        print(f"Using DC+sigmoid as colors, shape: {colors.shape}")
    
    print(f"Loaded {len(vertex)} Gaussians")
    print(f"  means: {means.shape}, quats: {quats.shape}, scales: {scales.shape}")
    print(f"  opacities: {opacities.shape}, colors: {colors.shape}")
    print(f"  color range: min={colors.min():.4f}, max={colors.max():.4f}, mean={colors.mean():.4f}")
    
    return means, quats, scales, opacities, colors, sh_degree


def load_cameras(cameras_json_path: str):
    """Load cameras from JSON."""
    with open(cameras_json_path, 'r') as f:
        data = json.load(f)
    
    if isinstance(data, dict):
        cameras = data.get('cameras', [data])
    else:
        cameras = data
    
    print(f"Loaded {len(cameras)} cameras")
    return cameras


def camera_to_matrices(camera: dict):
    """
    Convert camera dict to viewmat [4,4] and K [3,3].
    Handles COLMAP format: position, rotation, fx, fy, width, height.
    """
    # Position and rotation (COLMAP format)
    position = np.array(camera['position'], dtype=np.float32)  # world position
    rotation = np.array(camera['rotation'], dtype=np.float32)   # world-to-cam rotation [3,3]
    
    # viewmat = [R | -R @ t]
    t = -rotation @ position
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = rotation
    viewmat[:3, 3] = t
    
    # Intrinsics
    fx = camera['fx']
    fy = camera['fy']
    w = camera['width']
    h = camera['height']
    cx = w / 2.0
    cy = h / 2.0
    
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float32)
    
    return viewmat, K, w, h


def render(
    means, quats, scales, opacities, colors, sh_degree,
    viewmat, K, width, height,
    device: str
):
    """Render using gsplat rasterization."""
    # Add batch dimension
    viewmat = torch.tensor(viewmat, dtype=torch.float32, device=device)[None, :, :]  # [1, 4, 4]
    K = torch.tensor(K, dtype=torch.float32, device=device)[None, :, :]              # [1, 3, 3]
    
    # Render
    render_colors, render_alphas, meta = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat,
        Ks=K,
        width=width,
        height=height,
        sh_degree=sh_degree,
    )
    
    # render_colors: [1, height, width, 3]
    image = render_colors[0].cpu().numpy()
    
    # Simple clamping without gamma correction
    image = np.clip(image, 0, 1)
    image = (image * 255).astype(np.uint8)
    
    return image


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")
    
    # Paths
    ply_path = "./lerf_dataset/lerf_ovs/ramen/output/ramen_0_1/point_cloud/iteration_10000/point_cloud.ply"
    cameras_path = "./lerf_dataset/lerf_ovs/ramen/output/ramen_0_1/cameras.json"
    output_dir = Path("./renders")
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    print("Loading PLY...")
    means, quats, scales, opacities, colors, sh_degree = load_ply(ply_path, device)
    
    print("\nLoading cameras...")
    cameras = load_cameras(cameras_path)
    
    # Render
    print(f"\nRendering {len(cameras)} images...")
    for idx, cam in enumerate(cameras):
        print(f"  Camera {idx}...", end=" ", flush=True)
        
        viewmat, K, w, h = camera_to_matrices(cam)
        image = render(means, quats, scales, opacities, colors, sh_degree, viewmat, K, w, h, device)
        
        output_path = output_dir / f"render_{idx:03d}.png"
        Image.fromarray(image).save(output_path)
        print(f"saved to {output_path}")


if __name__ == "__main__":
    main()
