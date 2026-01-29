# DIM_CHANGES_README

This readme specifies the required code modifications for supporting variable model dimensionalities.

## openclip Encoder
- No changes: encoder consistently utilizes the base model configuration.

## siglip Encoder
- Model dimensions are internally mapped via a dictionary:
    - base: 768
    - large: 1024
    - huge: 1536

## Gaussian Model
- Refactor all hardcoded dimension constants (eg. 512, 768, 1536) to reference configuration parameters or hardcode.

## train.py
- No action required.

## Evaluation Scripts
- Replace hardcoded dimension here again.
