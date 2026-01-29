# PYTHONPATH=. python tools/lang_inference.py \
#     --config configs/inference/lang-pretrain-pt-v3m1-3dgs.py \
#     --checkpoint ckpts/model_best.pth \
#     --input-root /path/to/a/preprocessed/3dgs/npy/folder \
#     --output-dir /output/path

# DATASETS=("ramen" "teatime" "waldo_kitchen" "figurines" "lawn" "counter")
DATASET=$1

# for DATASET in "${DATASETS[@]}"; do
echo "Processing dataset: $DATASET"
PYTHONPATH=. python tools/lang_inference.py \
    --config configs/inference/lang-pretrain-pt-v3m1-3dgs.py \
    --checkpoint lang-pretrain-concat-scan-ppv2-matt-mcmc-wo-normal-contrastive.pth \
    --input-root ../scenesplatoutputs/$DATASET \
    --output-dir ../scenesplatoutputs/$DATASET
# done