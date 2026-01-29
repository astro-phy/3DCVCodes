"""
Fast Semantic Clustering of 3D Gaussians using MiniBatchKMeans.

Optimized for large-scale point clouds (millions of points).
Uses auto-estimated K via silhouette score on a sample.
"""

import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from plyfile import PlyData, PlyElement
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
import argparse
from typing import Tuple, Optional


class SemanticClusteringPipeline:
    def __init__(
        self, 
        features_path: str, 
        ply_path: str,
        n_clusters: Optional[int] = None,
        batch_size: int = 256
    ):
        """
        Initialize the clustering pipeline.
        
        Args:
            features_path: Path to preprocessed features (.pt file)
            ply_path: Path to original point cloud PLY file
            n_clusters: Number of clusters (auto-estimated if None)
            batch_size: MiniBatchKMeans batch size (larger = faster but more memory)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load features
        self.features = torch.load(features_path).to(self.device).float()
        print(f"✓ Loaded features: {self.features.shape}")
        
        # Normalize features
        self.features = torch.nn.functional.normalize(self.features, dim=-1)
        
        # Load PLY
        self.ply_data = PlyData.read(ply_path)
        self.ply_path = ply_path
        print(f"✓ Loaded PLY with {len(self.ply_data.elements[0].data)} vertices")
        
        # Store clustering parameters
        self.n_clusters = n_clusters
        self.batch_size = batch_size
        
        print(f"✓ MiniBatchKMeans batch_size={batch_size}")
        if n_clusters:
            print(f"✓ Using {n_clusters} clusters")
        else:
            print(f"✓ Will auto-estimate number of clusters")
    
    def _estimate_optimal_k(self, max_k: int = 20, sample_size: int = 50000) -> int:
        """
        Estimate optimal number of clusters using silhouette score on a sample.
        
        Args:
            max_k: Maximum number of clusters to test
            sample_size: Sample size for estimation
        
        Returns:
            Estimated optimal number of clusters
        """
        print(f"\nEstimating optimal k using silhouette score on {sample_size:,} samples...")
        
        features_np = self.features.cpu().numpy()
        
        # Sample if too large
        if len(features_np) > sample_size:
            idx = np.random.choice(len(features_np), sample_size, replace=False)
            sample = features_np[idx]
        else:
            sample = features_np
        
        best_k = 2
        best_score = -1
        
        for k in range(2, min(max_k + 1, len(sample) // 10)):
            kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=3, batch_size=256)
            labels = kmeans.fit_predict(sample)
            score = silhouette_score(sample, labels)
            print(f"  k={k:2d}: silhouette={score:.4f}", end="")
            
            if score > best_score:
                best_score = score
                best_k = k
                print(" ← best")
            else:
                print()
        
        print(f"\n✓ Optimal k estimated: {best_k} (silhouette={best_score:.4f})")
        return best_k
    
    def cluster_embeddings(self) -> Tuple[np.ndarray, int]:
        """
        Perform MiniBatchKMeans clustering on the embeddings (fast, scalable).
        
        Returns:
            cluster_ids: (N,) array of cluster IDs
            n_clusters: Number of clusters
        """
        features_np = self.features.cpu().numpy()
        
        # Estimate k if not provided
        if self.n_clusters is None:
            n_clusters = self._estimate_optimal_k()
        else:
            n_clusters = self.n_clusters
        
        print(f"\nClustering {features_np.shape[0]:,} Gaussians with MiniBatchKMeans...")
        print(f"  n_clusters={n_clusters}, batch_size={self.batch_size}")
        
        # Apply MiniBatchKMeans
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=self.batch_size,
            random_state=42,
            n_init=3,
            max_iter=100
        )
        cluster_ids = kmeans.fit_predict(features_np)
        
        print(f"✓ Clustering complete!")
        print(f"  Found {n_clusters} clusters")
        
        # Print cluster sizes
        print(f"\nCluster size distribution:")
        unique, counts = np.unique(cluster_ids, return_counts=True)
        for cluster_id, count in sorted(zip(unique, counts), key=lambda x: -x[1]):
            pct = 100 * count / len(cluster_ids)
            print(f"  Cluster {cluster_id:3d}: {count:8d} Gaussians ({pct:5.1f}%)")
        
        return cluster_ids, n_clusters
    
    def get_cluster_colors(self, cluster_ids: np.ndarray) -> np.ndarray:
        """
        Convert cluster IDs to RGB colors using a fixed colormap.
        
        Args:
            cluster_ids: (N,) array of cluster IDs
        
        Returns:
            (N, 3) RGB colors in 0-255 range
        """
        n_clusters = len(set(cluster_ids))
        
        # Create colormap with enough colors
        if n_clusters <= 20:
            cmap = plt.get_cmap("tab20")
            colors_float = np.array([cmap(i % cmap.N) for i in range(n_clusters)])[:, :3]
        elif n_clusters <= 40:
            cmap = plt.get_cmap("tab20b")
            colors_float = np.array([cmap(i % cmap.N) for i in range(n_clusters)])[:, :3]
        else:
            # Generate random colors for large number of clusters
            np.random.seed(42)
            colors_float = np.random.rand(n_clusters, 3)
        
        # Map cluster IDs to colors
        colors = colors_float[cluster_ids]
        
        return (colors * 255).astype(np.uint8)
    
    def save_clustered_ply(
        self, 
        cluster_ids: np.ndarray,
        output_path: str = None
    ) -> None:
        """
        Save Gaussians with cluster colors.
        Preserves all original Gaussian properties.
        
        Args:
            cluster_ids: (N,) array of cluster IDs
            output_path: Output PLY path
        """
        if output_path is None:
            base = Path(self.ply_path).stem
            output_path = Path(self.ply_path).parent / f"{base}_clustered.ply"
        
        print(f"\nCreating colored PLY with cluster IDs...")
        
        # Get colors from cluster IDs
        colors = self.get_cluster_colors(cluster_ids)
        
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
        
        # Add cluster ID
        new_dtype.append(('cluster_id', 'i4'))
        
        new_vertices = np.zeros(len(vertex_data), dtype=new_dtype)
        
        # Copy essential properties
        for field_name in essential_fields:
            if field_name in vertex_data.dtype.names:
                new_vertices[field_name] = vertex_data[field_name]
        
        # Set cluster colors
        new_vertices['red'] = colors[:, 0]
        new_vertices['green'] = colors[:, 1]
        new_vertices['blue'] = colors[:, 2]
        
        # Add cluster IDs
        new_vertices['cluster_id'] = cluster_ids
        
        # Create PLY element and save
        vertex_el = PlyElement.describe(new_vertices, 'vertex')
        ply_out = PlyData([vertex_el])
        ply_out.write(str(output_path))
        print(f"✓ Saved clustered segmentation: {output_path}")
    
    def save_legend(
        self, 
        cluster_ids: np.ndarray,
        output_path: str = None
    ) -> None:
        """Save a visual legend of the clusters and their distribution."""
        if output_path is None:
            base = Path(self.ply_path).stem
            output_path = Path(self.ply_path).parent / f"{base}_clustering_legend.png"
        
        n_clusters = len(set(cluster_ids))
        
        # Create figure
        fig_height = max(10, n_clusters * 0.4)
        fig, ax = plt.subplots(figsize=(14, fig_height))
        
        # Get colors
        if n_clusters <= 20:
            cmap = plt.get_cmap("tab20")
            colors_float = np.array([cmap(i % cmap.N) for i in range(n_clusters)])[:, :3]
        elif n_clusters <= 40:
            cmap = plt.get_cmap("tab20b")
            colors_float = np.array([cmap(i % cmap.N) for i in range(n_clusters)])[:, :3]
        else:
            np.random.seed(42)
            colors_float = np.random.rand(n_clusters, 3)
        
        # Draw color boxes with labels
        y_pos = 0
        for cluster_id in sorted(set(cluster_ids)):
            color = colors_float[cluster_id % len(colors_float)]
            count = np.sum(cluster_ids == cluster_id)
            pct = 100 * count / len(cluster_ids)
            
            ax.add_patch(plt.Rectangle((0, y_pos), 1, 1, facecolor=color, edgecolor='black', linewidth=0.5))
            label_text = f"Cluster {cluster_id:3d} | {count:6d} Gaussians ({pct:5.1f}%)"
            ax.text(1.1, y_pos + 0.5, label_text, va='center', fontsize=10, fontweight='bold', family='monospace')
            y_pos -= 1
        
        ax.set_xlim(-0.1, 6)
        ax.set_ylim(y_pos, 1)
        ax.axis('off')
        title = f'K-Means Clustering Results ({n_clusters} clusters, {len(cluster_ids):,} points)'
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved legend: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Fast semantic clustering of 3D Gaussians using MiniBatchKMeans"
    )
    parser.add_argument("features_path", type=str, help="Path to preprocessed features (.pt file)")
    parser.add_argument("ply_path", type=str, help="Path to PLY file")
    parser.add_argument(
        "--n_clusters",
        type=int,
        default=None,
        help="Number of clusters (auto-estimated if not specified)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1024,
        help="MiniBatchKMeans batch size (larger = faster but more memory)"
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
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("SceneSplat Semantic Clustering Pipeline (MiniBatchKMeans)")
    print("="*70)
    print(f"Features: {args.features_path}")
    print(f"PLY: {args.ply_path}")
    print(f"Batch size: {args.batch_size}")
    if args.n_clusters:
        print(f"Clusters: {args.n_clusters}")
    else:
        print(f"Clusters: auto-estimate")
    print("="*70 + "\n")
    
    # Create pipeline
    pipeline = SemanticClusteringPipeline(
        args.features_path,
        args.ply_path,
        n_clusters=args.n_clusters,
        batch_size=args.batch_size
    )
    
    # Perform clustering
    cluster_ids, n_clusters = pipeline.cluster_embeddings()
    
    # Save colored PLY
    pipeline.save_clustered_ply(cluster_ids, args.output)
    
    # Save legend
    legend_path = args.legend or (str(Path(args.output or args.ply_path).parent / "clustering_legend.png"))
    pipeline.save_legend(cluster_ids, legend_path)
    
    print("\n" + "="*70)
    print("✓ Clustering complete!")
    print("="*70)


if __name__ == "__main__":
    main()
