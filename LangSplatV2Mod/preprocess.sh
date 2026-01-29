# DATASETS=("ramen" "teatime" "figurines" "waldo_kitchen")
DATASETS=("lawn")

DATASET_ROOT="../3dovs/"
SAM_CKPT="../samckpts/sam_vit_h_4b8939.pth"

for DATASET in "${DATASETS[@]}"; do
    echo "Processing dataset: $DATASET"
    python preprocess_siglip2.py \
        --dataset_path="${DATASET_ROOT}/${DATASET}/" \
        --sam_ckpt_path="${SAM_CKPT}"
done
