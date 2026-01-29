import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor
from transformers.image_utils import load_image
import numpy as np
from scipy.spatial.distance import cosine


siglip_models = {
    "large": "google/siglip2-large-patch16-256", # output 1024
    "base": "google/siglip2-base-patch16-224", # output 768
    "giant": "google/siglip2-giant-opt-patch16-256", # output 512
}

def encode_image(image_input, model, processor) -> np.ndarray:
    """
    Encode an image using SigLIP2 model and return the embedding.
    """
    # Load and preprocess image
    if isinstance(image_input, str) and not image_input.startswith("http"):
        image = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, str):
        image = load_image(image_input)
    else:
        image = image_input
    
    inputs = processor(images=[image], return_tensors="pt").to(model.device)
    
    # Encode image
    with torch.no_grad():
        embedding = model.get_image_features(**inputs)
    
    return embedding.cpu().numpy()

def encode_text(text, model, processor) -> np.ndarray:
    """
    Encode text using SigLIP2 model and return the embedding.
    """
    inputs = processor(text=[text], padding="max_length", max_length=64, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        embedding = model.get_text_features(**inputs)
    
    return embedding.cpu().numpy()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python siglip2.py <image_path> [--random] [--test-query]")
        sys.exit(1)
    
    use_random = "--random" in sys.argv
    test_query = "--test-query" in sys.argv
    
    # Load model and processor once
    model_name = siglip_models['base']
    model = AutoModel.from_pretrained(model_name, device_map="auto").eval()
    processor = AutoProcessor.from_pretrained(model_name)
    
    print("using model:", model_name)
    if use_random:
        random_matrix = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
        image = Image.fromarray(random_matrix)
    else:
        image_path = sys.argv[1]
        image = image_path
    
    embedding = encode_image(image, model, processor)
    
    print(f"Image embedding shape: {embedding.shape}")
    
    if test_query:
        queries = ["chair", "cycle", "bicycle"]
        print(f"\nText-Image Similarity:")
        
        img_norm = embedding[0] / np.linalg.norm(embedding[0])
        
        for query in queries:
            text_embedding = encode_text(query, model, processor)
            text_norm = text_embedding[0] / np.linalg.norm(text_embedding[0])
            similarity = np.dot(img_norm, text_norm)
            print(f"  '{query}': {similarity:.4f}")
