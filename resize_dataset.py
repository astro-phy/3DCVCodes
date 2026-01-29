#!/usr/bin/env python3
"""
Script to resize all .jpg images in a folder.
The largest dimension is set to 1024 while maintaining aspect ratio.
"""

import os
import argparse
from pathlib import Path
from PIL import Image


def resize_images(input_folder, output_folder=None, max_dimension=1024):
    """
    Resize all .jpg images in a folder.
    
    Args:
        input_folder: Path to folder containing .jpg images
        output_folder: Path to save resized images (default: same as input)
        max_dimension: Maximum dimension size (default: 1024)
    """
    input_path = Path(input_folder)
    
    if not input_path.exists():
        print(f"Error: Input folder '{input_folder}' does not exist")
        return
    
    # Use input folder as output if not specified
    if output_folder is None:
        output_path = input_path
    else:
        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all .jpg files (case-insensitive)
    jpg_files = list(input_path.glob('*.jpg')) + list(input_path.glob('*.JPG')) + list(input_path.glob('*.jpeg')) + list(input_path.glob('*.JPEG'))
    
    if not jpg_files:
        print(f"No .jpg/.jpeg images found in '{input_folder}'")
        return
    
    print(f"Found {len(jpg_files)} image(s) to resize")
    
    for image_path in jpg_files:
        try:
            # Open image
            img = Image.open(image_path)
            
            # Get original dimensions
            width, height = img.size
            
            # Calculate new dimensions maintaining aspect ratio
            if width > height:
                # Width is larger
                new_width = max_dimension
                new_height = int((max_dimension / width) * height)
            else:
                # Height is larger or equal
                new_height = max_dimension
                new_width = int((max_dimension / height) * width)
            
            # Resize image
            resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Save resized image
            output_file = output_path / image_path.name
            resized_img.save(output_file, quality=95)
            
            print(f"✓ {image_path.name}: {width}x{height} → {new_width}x{new_height}")
            
        except Exception as e:
            print(f"✗ Error processing {image_path.name}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Resize all .jpg images in a folder to max dimension 1024, maintaining aspect ratio"
    )
    parser.add_argument(
        "input_folder",
        help="Path to folder containing .jpg images"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output folder for resized images (default: same as input)",
        default=None
    )
    parser.add_argument(
        "-d", "--dimension",
        type=int,
        default=1024,
        help="Maximum dimension size (default: 1024)"
    )
    
    args = parser.parse_args()
    
    resize_images(args.input_folder, args.output, args.dimension)
