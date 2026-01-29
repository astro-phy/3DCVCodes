"""
Semantic Segmentation of 3D Gaussians using SigLIP2 embeddings.

This script assigns each Gaussian to the most similar semantic category,
creating a full semantic segmentation map colored by category.
"""

import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from plyfile import PlyData, PlyElement
from transformers import AutoModel, AutoTokenizer
import argparse
from typing import List, Tuple, Dict


# ScanNet 200 semantic categories (first 20 most common)
SCANNET_CATEGORIES = [
    "wall", "floor", "ceiling",
    "door", "window", "bookshelf", "picture", "counter", "desk", "shelving", "curtain", "pillow", "mirror", "floor mat", "clothes", "ceiling light", "sofa", "bed", "cushion", "table", "chair",
    "toilet", "stair", "toilet seat", "bathtub", "cabinet", "vanity", "oven", "dishwasher", "washing machine", "refrigerator",
    "lamp", "sink", "trash can", "vase", "television", "laptop", "bottle", "bin", "basket", "shower",
    "box", "clothes", "painting", "bag", "phone", "shower curtain", "column", "bathtub", "toilet paper", "cabinet",
    "bench", "monitor", "microwave", "pot", "plant", "bucket", "blanket", "kitchenware", "toilet brush", "soap dispenser",
    "mattress", "towel", "drawer", "radiator", "bicycle", "laundry", "books", "screen", "printer", "tissue box"
]

# Extended categories (ScanNet 200+)
EXTENDED_CATEGORIES = SCANNET_CATEGORIES[:60]  # Top 60 categories


class SemanticSegmentationPipeline:
    def __init__(
        self, 
        features_path: str, 
        ply_path: str, 
        categories: List[str] = None,
        model_name: str = "siglip2-base-patch16-512"
    ):
        """
        Initialize the semantic segmentation pipeline.
        
        Args:
            features_path: Path to preprocessed features (.pt file)
            ply_path: Path to original point cloud PLY file
            categories: List of semantic categories (default: ScanNet top 20)
            model_name: SigLIP2 model identifier
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load features
        self.features = torch.load(features_path).to(self.device).float()
        print(f"✓ Loaded features: {self.features.shape}")
        
        # Normalize features
        self.features = torch.nn.functional.normalize(self.features, dim=-1)
        
        # Load model and tokenizer
        full_model_name = f"google/{model_name}"
        self.model = AutoModel.from_pretrained(full_model_name).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(full_model_name)
        self.model.eval()
        self.model_name = model_name
        
        # Load PLY
        self.ply_data = PlyData.read(ply_path)
        self.ply_path = ply_path
        print(f"✓ Loaded PLY with {len(self.ply_data.elements[0].data)} vertices")
        
        # Set categories
        self.categories = categories or SCANNET_CATEGORIES[:20]
        print(f"✓ Using {len(self.categories)} semantic categories")
        
        # Encode all categories once
        self.category_embeddings = None
        self._encode_categories()
    
    def _encode_categories(self) -> None:
        """Encode all semantic categories as text embeddings."""
        print(f"\nEncoding {len(self.categories)} categories...")
        
        # Add prefix matching SceneSplat training
        prompts = [f"this is a {cat}" for cat in self.categories]
        
        with torch.no_grad():
            # Tokenize all at once
            inputs = self.tokenizer(
                prompts,
                padding="max_length",
                max_length=64,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get text features
            category_embeddings = self.model.get_text_features(**inputs)
            
            # Normalize
            category_embeddings = category_embeddings / category_embeddings.norm(dim=-1, keepdim=True)
        
        self.category_embeddings = category_embeddings.cpu()
        print(f"✓ Category embeddings shape: {self.category_embeddings.shape}")
    
    def compute_semantic_map(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute semantic segmentation for all Gaussians.
        
        Returns:
            semantic_ids: (N,) array of semantic category indices
            confidences: (N,) array of confidence scores
        """
        print(f"\nComputing semantic segmentation for {self.features.shape[0]} Gaussians...")
        
        # Move category embeddings to device
        category_emb = self.category_embeddings.to(self.device)
        
        # Compute similarity matrix: (N_gaussians, N_categories)
        # similarities = features @ category_embeddings.T
        similarities = torch.matmul(self.features, category_emb.t())  # (N, C)
        
        # Get argmax and max values
        confidences, semantic_ids = torch.max(similarities, dim=1)
        
        semantic_ids = semantic_ids.cpu().numpy()
        confidences = confidences.cpu().numpy()
        
        print(f"✓ Semantic segmentation complete")
        print(f"\nSemantic category distribution:")
        unique, counts = np.unique(semantic_ids, return_counts=True)
        for cat_id, count in sorted(zip(unique, counts), key=lambda x: -x[1])[:15]:
            pct = 100 * count / len(semantic_ids)
            print(f"  {self.categories[cat_id]:20s}: {count:8d} Gaussians ({pct:5.1f}%)")
        
        return semantic_ids, confidences
    
    def get_category_colors(self, semantic_ids: np.ndarray, confidence_threshold: float = 0.0) -> np.ndarray:
        """
        Convert semantic IDs to RGB colors using a fixed colormap.
        
        Args:
            semantic_ids: (N,) array of semantic category indices
            confidence_threshold: Confidence threshold for coloring (0.0 to 1.0)
        
        Returns:
            (N, 3) RGB colors in 0-255 range
        """
        # Create a fixed colormap with distinct colors for each category
        num_cats = len(self.categories)
        cmap = plt.get_cmap("tab20c")  # 20 distinct colors
        
        # Create color palette - cycle through colors if more than 20 categories
        colors_float = np.array([cmap(i % 20) for i in range(num_cats)])[:, :3]
        
        # Map semantic IDs to colors
        colors = colors_float[semantic_ids]  # (N, 3)
        
        return (colors * 255).astype(np.uint8)
    
    def save_semantic_ply(
        self, 
        semantic_ids: np.ndarray, 
        confidences: np.ndarray,
        output_path: str = None
    ) -> None:
        """
        Save Gaussians with semantic category colors.
        Preserves all original Gaussian properties (opacity, scale, etc).
        Removes SH coefficients and uses only RGB colors.
        
        Args:
            semantic_ids: (N,) array of semantic category indices
            confidences: (N,) array of confidence scores
            output_path: Output PLY path
        """
        if output_path is None:
            base = Path(self.ply_path).stem
            output_path = Path(self.ply_path).parent / f"{base}_semantic.ply"
        
        print(f"\nCreating colored PLY with semantic categories...")
        
        # Get colors from semantic IDs
        colors = self.get_category_colors(semantic_ids)
        
        # Get original vertex data
        vertex_data = self.ply_data.elements[0].data
        
        # Build new dtype: keep essential properties, remove SH coefficients
        essential_fields = ['x', 'y', 'z', 'opacity', 'scale_0', 'scale_1', 'scale_2', 
                           'rot_0', 'rot_1', 'rot_2', 'rot_3']
        new_dtype = []
        
        # Add existing essential fields
        for field_name in vertex_data.dtype.names:
            if field_name in essential_fields:
                field_type = vertex_data.dtype.fields[field_name][0]
                new_dtype.append((field_name, field_type))
        
        # Add RGB colors
        new_dtype.extend([('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
        
        # Add semantic metadata
        new_dtype.extend([('semantic_id', 'u1'), ('confidence', 'f4')])
        
        new_vertices = np.zeros(len(vertex_data), dtype=new_dtype)
        
        # Copy essential properties
        for field_name in essential_fields:
            if field_name in vertex_data.dtype.names:
                new_vertices[field_name] = vertex_data[field_name]
        
        # Set semantic colors
        new_vertices['red'] = colors[:, 0]
        new_vertices['green'] = colors[:, 1]
        new_vertices['blue'] = colors[:, 2]
        
        # Add semantic metadata
        new_vertices['semantic_id'] = semantic_ids.astype(np.uint8)
        new_vertices['confidence'] = confidences.astype(np.float32)
        
        # Create PLY element and save
        vertex_el = PlyElement.describe(new_vertices, 'vertex')
        ply_out = PlyData([vertex_el])
        ply_out.write(str(output_path))
        print(f"✓ Saved semantic segmentation: {output_path}")
    
    def save_legend(self, output_path: str = None) -> None:
        """Save a visual legend of the semantic categories and colors."""
        if output_path is None:
            base = Path(self.ply_path).stem
            output_path = Path(self.ply_path).parent / f"{base}_semantic_legend.png"
        
        # Create figure
        num_cats = len(self.categories)
        fig_height = max(8, num_cats * 0.3)
        fig, ax = plt.subplots(figsize=(12, fig_height))
        
        # Get colormap
        cmap = plt.get_cmap("tab20c")
        colors_float = np.array([cmap(i % 20) for i in range(num_cats)])
        
        # Draw color boxes with labels
        y_pos = 0
        for i, category in enumerate(self.categories):
            color = colors_float[i]
            ax.add_patch(plt.Rectangle((0, y_pos), 1, 1, facecolor=color, edgecolor='black', linewidth=0.5))
            ax.text(1.1, y_pos + 0.5, f"{i+1:2d}. {category}", va='center', fontsize=10, fontweight='bold')
            y_pos -= 1
        
        ax.set_xlim(-0.1, 5)
        ax.set_ylim(y_pos, 1)
        ax.axis('off')
        ax.set_title(f'Semantic Categories Legend ({len(self.categories)} classes)', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved legend: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Create semantic segmentation map of 3D Gaussians"
    )
    parser.add_argument("features_path", type=str, help="Path to preprocessed features (.pt file)")
    parser.add_argument("ply_path", type=str, help="Path to PLY file")
    parser.add_argument(
        "--categories",
        type=str,
        default="scannet20",
        choices=["scannet20", "scannet60", "custom"],
        help="Semantic category set to use"
    )
    parser.add_argument(
        "--custom_categories_file",
        type=str,
        default=None,
        help="Path to file with custom categories (one per line)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output PLY path (optional)"
    )
    parser.add_argument(
        "--legend",
        type=str,
        default=None,
        help="Output legend image path (optional)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="siglip2-base-patch16-512",
        help="SigLIP2 model name (without 'google/' prefix)"
    )
    
    args = parser.parse_args()
    
    # Select categories
    if args.categories == "scannet20":
        categories = SCANNET_CATEGORIES[:20]
    elif args.categories == "scannet60":
        categories = SCANNET_CATEGORIES[:60]
    elif args.categories == "custom":
        if not args.custom_categories_file:
            raise ValueError("--custom_categories_file required for custom categories")
        with open(args.custom_categories_file) as f:
            categories = [line.strip() for line in f if line.strip()]
    
    print("\n" + "="*70)
    print("SceneSplat Semantic Segmentation Pipeline")
    print("="*70)
    print(f"Model: google/{args.model}")
    print(f"Categories: {len(categories)} ({args.categories})")
    print(f"Features: {args.features_path}")
    print(f"PLY: {args.ply_path}")
    print("="*70 + "\n")
    
    # Create pipeline
    pipeline = SemanticSegmentationPipeline(
        args.features_path,
        args.ply_path,
        categories=categories,
        model_name=args.model
    )
    
    # Compute semantic segmentation
    semantic_ids, confidences = pipeline.compute_semantic_map()
    
    # Save colored PLY
    pipeline.save_semantic_ply(semantic_ids, confidences, args.output)
    
    # Save legend if requested
    if args.legend or args.output:
        legend_path = args.legend or (str(Path(args.output or args.ply_path).parent / "semantic_legend.png"))
        pipeline.save_legend(legend_path)
    
    print("\n" + "="*70)
    print("✓ Semantic segmentation complete!")
    print("="*70)


if __name__ == "__main__":
    main()
