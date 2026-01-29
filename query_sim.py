import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from plyfile import PlyData, PlyElement
from transformers import AutoModel, AutoTokenizer
import argparse

class SigLIPVisualizationPipeline:
    def __init__(self, features_path: str, ply_path: str, model_name: str = "siglip2-base-patch16-512"):
        """
        Initialize the pipeline with embeddings and model.
        
        Args:
            features_path: Path to preprocessed_feat.pt (shape: [N, 768])
            ply_path: Path to original point cloud PLY file
            model_name: SigLIP2 model identifier (default: siglip2-base-patch16-512)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load features
        self.features = torch.load(features_path).to(self.device).float()
        print(f"Loaded features: {self.features.shape}")
        
        # Normalize features (already should be normalized, but ensure it)
        self.features = torch.nn.functional.normalize(self.features, dim=-1)
        
        # Load model and tokenizer - use google prefix as in SceneSplat
        full_model_name = f"google/{model_name}"
        self.model = AutoModel.from_pretrained(full_model_name).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(full_model_name)
        self.model.eval()
        self.model_name = model_name
        
        # Load PLY
        self.ply_data = PlyData.read(ply_path)
        self.ply_path = ply_path
        print(f"Loaded PLY with {len(self.ply_data.elements[0].data)} vertices")
    
    def encode_text(self, text: str, add_prefix: bool = True) -> torch.Tensor:
        """Encode text query using SigLIP2 text encoder, matching SceneSplat's approach."""
        # Add the same prefix used during training
        if add_prefix:
            prompt = f"{text}"
        else:
            prompt = text
        
        with torch.no_grad():
            # Match SceneSplat's tokenization for siglip2
            if self.model_name == "siglip2-base-patch16-512":
                inputs = self.tokenizer(
                    prompt, padding="max_length", max_length=64, return_tensors="pt"
                )
            else:
                # For siglip2 and variants: use max_length=64
                inputs = self.tokenizer(
                    prompt, padding="max_length", max_length=64, return_tensors="pt"
                )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            text_features = self.model.get_text_features(**inputs)
            # Normalize: divide by norm (matching SceneSplat)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    def compute_similarities(self, query: str) -> np.ndarray:
        """Compute cosine similarities between query and all embeddings.
        
        Returns raw normalized similarities in [-1, 1] range.
        Both embeddings are L2-normalized before similarity computation.
        """
        query_embedding = self.encode_text(query, add_prefix=True)
        
        # Ensure query embedding is normalized
        query_embedding = torch.nn.functional.normalize(query_embedding, dim=-1)
        
        # Ensure features are normalized
        features_normalized = torch.nn.functional.normalize(self.features, dim=-1)
        
        # Cosine similarity: (N, 768) @ (768, 1) = (N, 1)
        # Both query and features are L2-normalized, so dot product = cosine similarity
        similarities = torch.matmul(features_normalized, query_embedding.t()).squeeze().cpu().numpy()
        
        # Print statistics on raw similarities
        print(f"Similarity statistics (raw):")
        print(f"  Mean: {similarities.mean():.4f}")
        print(f"  Std:  {similarities.std():.4f}")
        print(f"  Min:  {similarities.min():.4f}")
        print(f"  Max:  {similarities.max():.4f}")
        
        return similarities
    
    def get_colors_from_similarities(self, similarities: np.ndarray, colormap: str = "hot") -> np.ndarray:
        """Convert raw similarity scores to RGB colors.
        
        Scales similarities from [min, max] to [0, 1] for colormap mapping.
        """
        # Scale from [min, max] to [0, 1]
        sim_min = similarities.min()
        sim_max = similarities.max()
        
        if sim_max > sim_min:
            similarities_normalized = (similarities - sim_min) / (sim_max - sim_min)
        else:
            similarities_normalized = np.zeros_like(similarities)
        
        cmap = plt.get_cmap(colormap)
        colors = cmap(similarities_normalized)[:, :3]  # Drop alpha channel
        return (colors * 255).astype(np.uint8)
    
    def visualize_query(self, query: str, output_path: str = None, colormap: str = "hot"):
        """
        Compute similarities and save colored PLY.
        Preserves all original Gaussian properties (opacity, scale, etc).
        Removes SH coefficients and uses only RGB colors.
        
        Args:
            query: Text query (e.g., "chair")
            output_path: Output PLY path. If None, appends query to original path.
            colormap: Matplotlib colormap name
        """
        print(f"Processing query: '{query}'")
        similarities = self.compute_similarities(query)
        colors = self.get_colors_from_similarities(similarities, colormap)
        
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
        
        new_vertices = np.zeros(len(vertex_data), dtype=new_dtype)
        
        # Copy essential properties
        for field_name in essential_fields:
            if field_name in vertex_data.dtype.names:
                new_vertices[field_name] = vertex_data[field_name]
        
        # Set query-based colors
        new_vertices['red'] = colors[:, 0]
        new_vertices['green'] = colors[:, 1]
        new_vertices['blue'] = colors[:, 2]
        
        # Create PLY element and save
        vertex_el = PlyElement.describe(new_vertices, 'vertex')
        ply_out = PlyData([vertex_el])
        
        # Save
        if output_path is None:
            base = Path(self.ply_path).stem
            output_path = Path(self.ply_path).parent / f"{base}_{query}.ply"
        
        ply_out.write(output_path)
        print(f"Saved colored PLY: {output_path}")
        
        # Print statistics
        print(f"Similarity range: [{similarities.min():.3f}, {similarities.max():.3f}]")
        print(f"Mean similarity: {similarities.mean():.3f}")


# Example usage
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SigLIP query visualization for 3D Gaussians")
    parser.add_argument("features_path", type=str, help="Path to preprocessed features (.pt file)")
    parser.add_argument("ply_path", type=str, help="Path to PLY file")
    parser.add_argument("--query", type=str, default="chair", help="Text query (default: 'chair')")
    parser.add_argument("--colormap", type=str, default="turbo", help="Matplotlib colormap (default: 'plasma')")
    parser.add_argument("--output", type=str, default=None, help="Output PLY path (optional)")
    parser.add_argument("--model", type=str, default="siglip2-base-patch16-512", 
                        help="SigLIP2 model name (without 'google/' prefix)")
    parser.add_argument("--no_prefix", action="store_true", help="Don't add 'this is a' prefix to query")
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("SceneSplat-compatible Text Query Visualization")
    print("="*60)
    print(f"Model: google/{args.model}")
    print(f"Query: '{args.query}' (with prefix: {'this is a ' + args.query})")
    print("="*60 + "\n")
    
    pipeline = SigLIPVisualizationPipeline(args.features_path, args.ply_path, args.model)
    pipeline.visualize_query(args.query, output_path=args.output, colormap=args.colormap)
