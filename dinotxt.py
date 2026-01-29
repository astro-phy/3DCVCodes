import sys
import torch
import urllib
from PIL import Image

import sys
sys.path.append('/mnt/home/deveshkumar/dinov2')


from dinov2.hub.dinotxt import dinov2_vitl14_reg4_dinotxt_tet1280d20h24l, get_tokenizer
from dinov2.data.transforms import make_classification_eval_transform


def load_image_from_url(url: str) -> Image.Image:
    """Load an image from a URL."""
    with urllib.request.urlopen(url) as f:
        return Image.open(f).convert("RGB")


def load_image_from_file(file_path: str) -> Image.Image:
    """Load an image from a local file."""
    return Image.open(file_path).convert("RGB")


def get_similarity_scores(model, image, text_queries):
    """
    Compute similarity scores between an image and text queries.
    
    Args:
        model: DinoTxt model
        image: PIL Image
        text_queries: List of text queries
    
    Returns:
        Similarity scores dictionary with query -> score mapping
    """
    image_preprocess = make_classification_eval_transform()
    image_tensor = torch.stack([image_preprocess(image)], dim=0).cuda()
    tokenizer = get_tokenizer()
    
    tokenized_texts = tokenizer.tokenize(text_queries).cuda()
    
    with torch.autocast('cuda', dtype=torch.float):
        with torch.no_grad():
            image_features = model.encode_image(image_tensor)
            text_features = model.encode_text(tokenized_texts)
    
    # Normalize features
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)
    
    # Compute similarity (text_features @ image_features.T)
    similarity = text_features.cpu().float().numpy() @ image_features.cpu().float().numpy().T
    
    # Create results dictionary
    results = {query: similarity[i, 0] for i, query in enumerate(text_queries)}
    return results


def main():
    """Main test function."""
    print("Loading DinoTxt model...")
    model = dinov2_vitl14_reg4_dinotxt_tet1280d20h24l().cuda()
    
    # Example queries
    queries = ['chair', 'car', 'table']
    
    print("\n" + "="*50)
    print("Testing with sample image from URL")
    print("="*50)
    
    # Load sample image from URL
    # EXAMPLE_IMAGE_URL = "https://dl.fbaipublicfiles.com/dinov2/images/example.jpg"
    # print(f"Loading image from: {EXAMPLE_IMAGE_URL}")
    img = load_image_from_file('../cycle.jpg')
    
    # Get similarity scores
    print(f"\nComputing similarity scores for queries: {queries}")
    results = get_similarity_scores(model, img, queries)
    
    # Print results
    print("\nSimilarity Scores:")
    print("-" * 50)
    for query, score in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"  {query:15s}: {score:.4f}")
    
    print("\n" + "="*50)
    print("Test completed successfully!")
    print("="*50)


if __name__ == "__main__":
    main()
