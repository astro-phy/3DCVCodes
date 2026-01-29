#!/usr/bin/env python3
"""
Semantic IoU Evaluation for 3D Gaussian Splatting with Language Features.
Renders semantic features per-pixel and computes IoU against ground truth masks.
"""

import json
import numpy as np
import torch
from pathlib import Path
from plyfile import PlyData
from PIL import Image
import matplotlib.pyplot as plt
from transformers import AutoModel, AutoProcessor
from gsplat import rasterization
import cv2


# ============== SigLIP2 Setup ==============
SIGLIP_MODELS = {
    "base": "google/siglip2-base-patch16-512",   # 768
    "large": "google/siglip2-large-patch16-256", # 1024
    "giant": "google/siglip2-giant-opt-patch16-256", # 1536
}


def load_siglip_model(model_size="base", device="cuda"):
    """Load SigLIP2 model and processor."""
    model_name = SIGLIP_MODELS[model_size]
    print(f"Loading SigLIP2 model: {model_name}")
    model = AutoModel.from_pretrained(model_name, device_map=device).eval()
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


def encode_text(text: str, model, processor) -> np.ndarray:
    """Encode text using SigLIP2 model."""
    inputs = processor(text=[text], padding="max_length", max_length=64, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        embedding = model.get_text_features(**inputs)
    
    embedding = embedding.float()  # Ensure float32
    
    # L2 normalize text embedding for consistent similarity computation
    embedding = torch.nn.functional.normalize(embedding, p=2, dim=-1)
    
    emb_np = embedding.cpu().numpy()[0]
    
    # Debug: Check text embedding (should be normalized)
    emb_norm = np.linalg.norm(emb_np)
    print(f"        Text embedding norm={emb_norm:.4f}, range=[{emb_np.min():.4f}, {emb_np.max():.4f}]")
    
    return emb_np


# ============== Gaussian Loading ==============
def load_ply(ply_path: str, device: str):
    """Load Gaussian parameters from PLY file."""
    ply_data = PlyData.read(ply_path)
    vertex = ply_data['vertex'].data
    
    means = torch.tensor(
        np.vstack([vertex['x'], vertex['y'], vertex['z']]).T,
        dtype=torch.float32, device=device
    )
    
    quats = torch.tensor(
        np.vstack([vertex['rot_0'], vertex['rot_1'], vertex['rot_2'], vertex['rot_3']]).T,
        dtype=torch.float32, device=device
    )
    
    scales = torch.tensor(
        np.vstack([vertex['scale_0'], vertex['scale_1'], vertex['scale_2']]).T,
        dtype=torch.float32, device=device
    )
    scales = torch.exp(scales)  # Convert from log space
    
    opacities = torch.tensor(vertex['opacity'], dtype=torch.float32, device=device)
    opacities = torch.sigmoid(opacities)  # Convert from logit
    
    # Load SH DC component for RGB rendering (for debugging)
    dc = np.vstack([vertex['f_dc_0'], vertex['f_dc_1'], vertex['f_dc_2']]).T  # [N, 3]
    colors_dc = 1.0 / (1.0 + np.exp(-dc))  # Sigmoid to [0, 1]
    colors = torch.tensor(colors_dc, dtype=torch.float32, device=device)
    
    print(f"Loaded {len(vertex)} Gaussians from PLY")
    return means, quats, scales, opacities, colors


def load_features(feat_path: str, device: str):
    """Load semantic features [N, 768]."""
    features = torch.load(feat_path, map_location=device)
    features = features.float()  # Ensure float32
    
    # Debug: Check feature statistics BEFORE normalization
    print(f"Loaded features: {features.shape}, dtype: {features.dtype}")
    print(f"  Raw feature stats: min={features.min():.4f}, max={features.max():.4f}, mean={features.mean():.4f}, std={features.std():.4f}")
    print(f"  Raw feature norms: min={features.norm(dim=-1).min():.4f}, max={features.norm(dim=-1).max():.4f}, mean={features.norm(dim=-1).mean():.4f}")
    
    # L2 normalize features for better rendering and similarity computation
    features = torch.nn.functional.normalize(features, p=2, dim=-1)
    print(f"  After L2 norm: min={features.min():.4f}, max={features.max():.4f}, mean={features.mean():.4f}, std={features.std():.4f}")
    print(f"  After L2 norm norms: min={features.norm(dim=-1).min():.4f}, max={features.norm(dim=-1).max():.4f}, mean={features.norm(dim=-1).mean():.4f}")
    
    return features


# ============== Camera Loading ==============
def load_cameras(cameras_json_path: str):
    """Load cameras from JSON."""
    with open(cameras_json_path, 'r') as f:
        data = json.load(f)
    
    if isinstance(data, dict):
        cameras = data.get('cameras', [data])
    else:
        cameras = data
    
    return cameras


def camera_to_matrices(camera: dict):
    """Convert camera dict to viewmat and K matrices."""
    position = np.array(camera['position'], dtype=np.float32)
    rotation = np.array(camera['rotation'], dtype=np.float32)
    
    # The rotation in cameras.json might be stored transposed
    # Try: R.T if the original doesn't work
    R = rotation.T  # Transpose the rotation matrix
    
    t = -R @ position
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = t
    
    fx, fy = camera['fx'], camera['fy']
    w, h = camera['width'], camera['height']
    
    # Use (w-1)/2 and (h-1)/2 for principal point (pixel center convention)
    cx = camera.get('cx', (w - 1) / 2.0)
    cy = camera.get('cy', (h - 1) / 2.0)
    
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    
    # Debug: print camera params
    print(f"    Camera intrinsics: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    print(f"    Image size from camera: {w}x{h}")
    
    return viewmat, K, w, h


def get_camera_by_name(cameras: list, img_name: str):
    """Find camera matching the image name."""
    # Try exact match first
    for cam in cameras:
        if cam.get('img_name') == img_name:
            return cam
    
    # Try without extension
    img_stem = Path(img_name).stem
    for cam in cameras:
        cam_name = cam.get('img_name', '')
        if Path(cam_name).stem == img_stem:
            return cam
    
    return None


# ============== Rendering ==============
def render_rgb(
    means, quats, scales, opacities, colors,
    viewmat, K, width, height, device
):
    """
    Render RGB image for debugging camera alignment.
    Returns: [H, W, 3] RGB image as uint8
    """
    viewmat_t = torch.tensor(viewmat, dtype=torch.float32, device=device)[None]
    K_t = torch.tensor(K, dtype=torch.float32, device=device)[None]
    
    render_colors, render_alphas, meta = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,  # [N, 3]
        viewmats=viewmat_t,
        Ks=K_t,
        width=width,
        height=height,
        sh_degree=None,
    )
    
    # [1, H, W, 3] -> [H, W, 3]
    rgb = render_colors[0].cpu().numpy()
    rgb = np.clip(rgb, 0, 1)
    rgb = (rgb * 255).astype(np.uint8)
    
    return rgb


def render_features(
    means, quats, scales, opacities, features,
    viewmat, K, width, height, device
):
    """
    Render semantic features to image plane.
    Returns: [H, W, feat_dim] feature map
    """
    viewmat = torch.tensor(viewmat, dtype=torch.float32, device=device)[None]
    K = torch.tensor(K, dtype=torch.float32, device=device)[None]
    
    # Render features directly - gsplat will alpha-composite them
    render_features, render_alphas, meta = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=features,  # [N, 768] -> renders to [1, H, W, 768]
        viewmats=viewmat,
        Ks=K,
        width=width,
        height=height,
        sh_degree=None,  # No SH, direct feature rendering
    )
    
    # render_features: [1, H, W, feat_dim]
    feat_map = render_features[0]  # [H, W, feat_dim]
    alpha_map = render_alphas[0, ..., 0]  # [H, W]
    
    # Debug: Check rendered feature statistics
    print(f"    Rendered feature map stats:")
    print(f"      Shape: {feat_map.shape}")
    print(f"      Range: [{feat_map.min():.4f}, {feat_map.max():.4f}]")
    print(f"      Mean: {feat_map.mean():.4f}, Std: {feat_map.std():.4f}")
    print(f"      Alpha coverage: min={alpha_map.min():.4f}, max={alpha_map.max():.4f}, mean={alpha_map.mean():.4f}")
    print(f"      Pixels with alpha > 0.5: {(alpha_map > 0.5).sum().item()} / {alpha_map.numel()}")
    
    return feat_map, alpha_map


# ============== Ground Truth Loading ==============
def load_labelme_json(json_path: str):
    """
    Load labelme format JSON and extract objects with masks.
    Returns list of (category, mask) tuples.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    info = data.get('info', {})
    width = info.get('width', 0)
    height = info.get('height', 0)
    
    objects = []
    for obj in data.get('objects', []):
        category = obj.get('category', 'unknown')
        segmentation = obj.get('segmentation', [])
        
        if not segmentation:
            continue
        
        # Create mask from polygon points
        mask = np.zeros((height, width), dtype=np.uint8)
        
        # segmentation is list of [x, y, ?] points
        points = []
        for pt in segmentation:
            if len(pt) >= 2:
                points.append([pt[0], pt[1]])
        
        if len(points) >= 3:
            pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 1)
        
        objects.append({
            'category': category,
            'mask': mask,
            'area': obj.get('area', 0)
        })
    
    return objects, width, height


# ============== Metrics ==============
def compute_cosine_similarity(feat_map: torch.Tensor, text_embedding: np.ndarray):
    """
    Compute cosine similarity between feature map and text embedding.
    Both inputs should be pre-normalized for best results.
    feat_map: [H, W, D]
    text_embedding: [D]
    Returns: [H, W] similarity map in [-1, 1]
    """
    # Re-normalize feature map (alpha compositing can denormalize)
    feat_norm = torch.nn.functional.normalize(feat_map, p=2, dim=-1)
    
    # Normalize text embedding (should already be normalized from encode_text)
    text_tensor = torch.tensor(text_embedding, dtype=feat_map.dtype, device=feat_map.device)
    text_norm = torch.nn.functional.normalize(text_tensor.unsqueeze(0), p=2, dim=-1).squeeze(0)
    
    # Cosine similarity (dot product of normalized vectors)
    similarity = torch.einsum('hwc,c->hw', feat_norm, text_norm)
    
    # Debug: Check similarity statistics
    print(f"      Similarity stats: min={similarity.min():.4f}, max={similarity.max():.4f}, mean={similarity.mean():.4f}")
    print(f"      Pixels with sim > 0.5: {(similarity > 0.5).sum().item()} / {similarity.numel()}")
    
    return similarity


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray):
    """Compute IoU between prediction and ground truth masks."""
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    
    if union == 0:
        return 0.0
    
    return intersection / union


def scale_and_threshold(similarity_map: np.ndarray, gt_mask: np.ndarray, threshold: float = 0.5):
    """
    Scale similarity map to [0, 1] using min-max normalization.
    Apply fixed threshold for fair comparison across datasets.
    
    Args:
        similarity_map: Raw similarity scores
        gt_mask: Ground truth binary mask
        threshold: Fixed threshold in [0, 1] (default 0.5)
    
    Returns:
        iou: IoU score with fixed threshold
        scaled_map: Similarity map scaled to [0, 1]
        pred_mask: Binary prediction mask
    """
    # Min-max normalization to [0, 1]
    min_val, max_val = similarity_map.min(), similarity_map.max()
    if max_val > min_val:
        scaled_map = (similarity_map - min_val) / (max_val - min_val)
    else:
        # All values are the same
        scaled_map = np.zeros_like(similarity_map)
    
    # Apply fixed threshold
    pred_mask = scaled_map > threshold
    iou = compute_iou(pred_mask, gt_mask)
    
    return iou, scaled_map, pred_mask.astype(np.uint8)


def compute_accuracy(similarity_map: np.ndarray, gt_mask: np.ndarray):
    """
    Compute accuracy by finding the pixel with highest similarity
    and checking if it's within the ground truth mask.
    
    Args:
        similarity_map: Raw similarity scores [H, W]
        gt_mask: Ground truth binary mask [H, W]
    
    Returns:
        accuracy: 1 if max similarity pixel is in gt_mask, 0 otherwise
        max_coord: (y, x) coordinates of maximum similarity pixel
        max_similarity: Value at the maximum similarity pixel
    """
    # Find pixel with highest similarity
    max_idx = np.argmax(similarity_map)
    max_y, max_x = np.unravel_index(max_idx, similarity_map.shape)
    max_similarity = similarity_map[max_y, max_x]
    
    # Check if this pixel is in the ground truth mask
    accuracy = 1 if gt_mask[max_y, max_x] > 0 else 0
    
    return accuracy, (max_y, max_x), max_similarity


# ============== Visualization ==============
def save_heatmap(similarity_map: np.ndarray, output_path: str, title: str = None):
    """Save similarity heatmap with turbo colormap scaled to [0, 1]."""
    plt.figure(figsize=(10, 8))
    # Similarity is already scaled to [0, 1]
    plt.imshow(similarity_map, cmap='turbo', vmin=0, vmax=1)
    plt.colorbar(label='Scaled Similarity [0, 1]')
    if title:
        plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_comparison(
    gt_rgb_image: np.ndarray,
    rendered_rgb_image: np.ndarray,
    similarity_map: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    output_path: str,
    category: str,
    iou: float
):
    """Save comparison figure with GT RGB, Rendered RGB, heatmap, GT mask, and prediction."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    
    axes[0, 0].imshow(gt_rgb_image)
    axes[0, 0].set_title('GT RGB Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(rendered_rgb_image)
    axes[0, 1].set_title('Rendered RGB')
    axes[0, 1].axis('off')
    
    # Similarity is already scaled to [0, 1]
    im = axes[0, 2].imshow(similarity_map, cmap='turbo', vmin=0, vmax=1)
    axes[0, 2].set_title(f'Similarity Heatmap')
    axes[0, 2].axis('off')
    plt.colorbar(im, ax=axes[0, 2], fraction=0.046)
    
    axes[1, 0].imshow(gt_mask, cmap='gray')
    axes[1, 0].set_title('Ground Truth Mask')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(pred_mask, cmap='gray')
    axes[1, 1].set_title(f'Prediction (IoU: {iou:.3f})')
    axes[1, 1].axis('off')
    
    axes[1, 2].axis('off')

    
    plt.suptitle(f'Query: "{category}"', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


# ============== Main Evaluation ==============
def evaluate_scene(
    ply_path: str,
    feat_path: str,
    cameras_path: str,
    labels_dir: str,
    images_dir: str,
    output_dir: str,
    device: str = "cuda",
    siglip_size: str = "base"
):
    """Run full evaluation on a scene."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load models
    siglip_model, siglip_processor = load_siglip_model(siglip_size, device)
    
    # Load Gaussians
    print("\nLoading Gaussians...")
    means, quats, scales, opacities, colors = load_ply(ply_path, device)
    
    # Load features
    print("Loading features...")
    features = load_features(feat_path, device)
    
    assert len(means) == len(features), f"Mismatch: {len(means)} Gaussians vs {len(features)} features"
    
    # Load cameras
    print("Loading cameras...")
    cameras = load_cameras(cameras_path)
    print(f"Found {len(cameras)} cameras")
    
    # Find all label files
    labels_dir = Path(labels_dir)
    label_files = sorted(labels_dir.glob("frame_*.json"))

    print(f"Found {len(label_files)} label files")
    
    all_results = []
    
    # Determine image extension and naming pattern
    import os
    image_files = sorted(os.listdir(images_dir))
    first_img = image_files[1] if image_files else ""
    if first_img.startswith("frame_"):
        img_pattern = "frame"
        img_extension = ".jpg"
    elif first_img.upper().startswith("DSCF"):
        img_pattern = "dscf"
        img_extension = ".JPG"
    else:
        # Assume pattern like XX.jpg (e.g., 00.jpg, 01.jpg, etc.)
        img_pattern = "number"
        img_extension = Path(first_img).suffix if first_img else ".jpg"

    for label_file in label_files:
        frame_name = label_file.stem  # e.g., "frame_00002", "DSCFXXXX", or "00"
        if img_pattern == "frame":
            img_name = f"{frame_name}{img_extension}"
        elif img_pattern == "dscf":
            # get all images, sort by name and get the frame_n <- nth image
            all_images = sorted(Path(images_dir).glob(f"*{img_extension}"))
            try:
                frame_idx = int(frame_name.split("_")[-1])
            except Exception:
                frame_idx = 0
            if frame_idx < len(all_images):
                img_name = all_images[frame_idx].name
            else:
                img_name = all_images[0].name if all_images else ""
        elif img_pattern == "number":
            # e.g., frame_name is "00", "01", etc.
            img_name = f"{frame_name}{img_extension}"
        else:
            img_name = f"{frame_name}{img_extension}"


        print(f"\n{'='*60}")
        print(f"Processing: {img_name}")
        
        # Find matching camera
        camera = get_camera_by_name(cameras, img_name)
        if camera is None:
            print(f"  WARNING: No camera found for {img_name}, skipping")
            continue
        
        # Load ground truth
        objects, gt_width, gt_height = load_labelme_json(str(label_file))
        if not objects:
            print(f"  WARNING: No objects in {label_file}, skipping")
            continue
        
        print(f"  Found {len(objects)} objects: {[o['category'] for o in objects]}")
        
        # Get camera matrices
        viewmat, K, width, height = camera_to_matrices(camera)
        print(f"  Camera: {camera.get('img_name', 'unknown')}, size: {width}x{height}")
        
        # Render RGB for alignment check
        print("  Rendering RGB...")
        rendered_rgb = render_rgb(
            means, quats, scales, opacities, colors,
            viewmat, K, width, height, device
        )
        
        # Render features
        print("  Rendering features...")
        feat_map, alpha_map = render_features(
            means, quats, scales, opacities, features,
            viewmat, K, width, height, device
        )
        
        # Load GT RGB image for visualization
        rgb_path = Path(images_dir) / img_name
        if rgb_path.exists():
            gt_rgb_image = np.array(Image.open(rgb_path))
            gt_img_h, gt_img_w = gt_rgb_image.shape[:2]
            print(f"  GT image size: {gt_img_w}x{gt_img_h}")
            
            # Check for resolution mismatch
            if gt_img_w != width or gt_img_h != height:
                print(f"  WARNING: Resolution mismatch! Camera: {width}x{height}, GT image: {gt_img_w}x{gt_img_h}")
                print(f"  This could cause alignment issues!")
        else:
            gt_rgb_image = np.zeros((height, width, 3), dtype=np.uint8)
            print(f"  WARNING: GT RGB image not found at {rgb_path}")
        
        # Resize if needed (GT might be different size than render)
        if (gt_height, gt_width) != (height, width):
            print(f"  Resizing: GT ({gt_width}x{gt_height}) -> Render ({width}x{height})")
            # Resize GT masks to render size
            scale_factor = (height / gt_height, width / gt_width)
        else:
            scale_factor = None
        
        # Process each object
        frame_results = []
        frame_accuracies = []
        for obj in objects:
            category = obj['category']
            gt_mask = obj['mask']
            
            # Resize GT mask if needed
            if scale_factor is not None:
                gt_mask = cv2.resize(
                    gt_mask.astype(np.float32), 
                    (width, height), 
                    interpolation=cv2.INTER_NEAREST
                ).astype(np.uint8)
            
            print(f"  Evaluating: '{category}'")
            
            # Encode text
            text_embedding = encode_text(category, siglip_model, siglip_processor)
            
            # Compute similarity
            similarity = compute_cosine_similarity(feat_map, text_embedding)
            similarity_np = similarity.cpu().numpy()
            
            # Scale to [0, 1] and apply fixed threshold
            iou, scaled_similarity, pred_mask = scale_and_threshold(similarity_np, gt_mask, threshold=0.7)
            
            # Compute accuracy
            accuracy, max_coord, max_sim = compute_accuracy(similarity_np, gt_mask)
            frame_accuracies.append(accuracy)
            
            print(f"    IoU (threshold=0.6): {iou:.4f}")
            print(f"    Accuracy: {accuracy}")
            print(f"    Max similarity at ({max_coord[0]}, {max_coord[1]}): {max_sim:.4f}, in gt_mask: {bool(accuracy)}")
            print(f"    Raw similarity range: [{similarity_np.min():.3f}, {similarity_np.max():.3f}]")
            print(f"    Scaled similarity range: [{scaled_similarity.min():.3f}, {scaled_similarity.max():.3f}]")
            
            # Save outputs
            category_str = category.replace(" ", "_").replace("/", "_")
            
            # Save heatmap
            # heatmap_path = output_dir / f"{frame_name}_{category_str}_heatmap.png"
            # save_heatmap(scaled_similarity, str(heatmap_path), f'"{category}" scaled similarity')
            
            # Save comparison
            comparison_path = output_dir / f"{frame_name}_{category_str}_comparison.png"
            save_comparison(
                gt_rgb_image, rendered_rgb, scaled_similarity, gt_mask, pred_mask,
                str(comparison_path), category, iou
            )
            
            frame_results.append({
                'category': category,
                'iou': iou,
                'threshold': 0.7,
                'accuracy': accuracy,
                'max_similarity': float(max_sim),
                'raw_similarity_min': float(similarity_np.min()),
                'raw_similarity_max': float(similarity_np.max()),
                'raw_similarity_mean': float(similarity_np.mean()),
                'scaled_similarity_min': float(scaled_similarity.min()),
                'scaled_similarity_max': float(scaled_similarity.max()),
                'scaled_similarity_mean': float(scaled_similarity.mean()),
            })
            
            all_results.append({
                'frame': frame_name,
                'category': category,
                'iou': iou,
                'accuracy': accuracy,
            })
        
        # Save frame results
        frame_results_path = output_dir / f"{frame_name}_results.json"
        with open(frame_results_path, 'w') as f:
            json.dump(frame_results, f, indent=2)
        
        # Print per-frame stats
        if frame_results:
            frame_ious = [r['iou'] for r in frame_results]
            print(f"\n  Frame '{frame_name}' Stats:")
            print(f"    Mean IoU: {np.mean(frame_ious):.4f}")
            print(f"    Min IoU: {min(frame_ious):.4f}")
            print(f"    Max IoU: {max(frame_ious):.4f}")
            print(f"    Mean Accuracy: {np.mean(frame_accuracies):.4f}")
            print(f"    Accuracies: {frame_accuracies}")
            for res in frame_results:
                print(f"      {res['category']}: IoU={res['iou']:.4f}, Acc={res['accuracy']}")
    
    # Summary
    print(f"\n{'='*30}")
    print("SUMMARY")
    print(f"{'='*30}")
    
    if all_results:
        ious = [r['iou'] for r in all_results]
        accuracies = [r['accuracy'] for r in all_results]
        mean_iou = np.mean(ious)
        mean_accuracy = np.mean(accuracies)
        
        print(f"Total evaluations: {len(all_results)}")
        print(f"Mean IoU: {mean_iou:.4f}")
        print(f"Min IoU: {min(ious):.4f}")
        print(f"Max IoU: {max(ious):.4f}")
        print(f"\nMean Accuracy: {mean_accuracy:.4f}")
        print(f"Correct predictions: {sum(accuracies)} / {len(accuracies)}")
        
        # Per-category summary
        categories = set(r['category'] for r in all_results)
        print(f"\nPer-category IoU & Accuracy:")
        for cat in sorted(categories):
            cat_ious = [r['iou'] for r in all_results if r['category'] == cat]
            cat_accs = [r['accuracy'] for r in all_results if r['category'] == cat]
            print(f"  {cat}: IoU={np.mean(cat_ious):.4f}, Acc={np.mean(cat_accs):.4f} (n={len(cat_ious)})")
        
        # Save summary
        summary = {
            'mean_iou': mean_iou,
            'mean_accuracy': mean_accuracy,
            'num_evaluations': len(all_results),
            'accuracy_count': int(sum(accuracies)),
            'per_frame': all_results,
        }
        with open(output_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\nResults saved to: {output_dir}")
    else:
        print("No results to summarize")
    
    return all_results


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    root_folder = './lerf/'
    dataset = 'counter'
    scene_idx = 1
    
    # Paths for ramen scene
    ply_path = f"{root_folder}/{dataset}/output/{dataset}_0_{scene_idx}/point_cloud/iteration_10000/point_cloud.ply"
    feat_path = f"./scenesplatoutputs/{dataset}/{dataset}_feat.pt"
    cameras_path = f"{root_folder}/{dataset}/output/{dataset}_0_{scene_idx}/cameras.json"
    labels_dir = f"{root_folder}/label/{dataset}"
    images_dir = f"{root_folder}/{dataset}/images"
    output_dir = f"./scenesplat_eval_outputs/{dataset}"
    
    evaluate_scene(
        ply_path=ply_path,
        feat_path=feat_path,
        cameras_path=cameras_path,
        labels_dir=labels_dir,
        images_dir=images_dir,
        output_dir=output_dir,
        device=device,
        siglip_size="base"
    )


if __name__ == "__main__":
    main()
