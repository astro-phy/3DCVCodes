# python scripts/preprocess_gs.py --input ../extras/room/point_cloud/iteration_30000/point_cloud.ply --output ../scenesplatoutputs/room/

DATASETS=("bicycle"  "bonsai"  "counter"  "drjohnson"  "flowers"  "garden"  "kitchen"  "playroom"  "room"  "stump"  "train"  "treehill"  "truck")

for DATASET_NAME in "${DATASETS[@]}"
do
    echo "Processing dataset: $DATASET_NAME"
    mkdir -p ../scenesplatoutputs/${DATASET_NAME}/
    python preprocess_gs.py \
        --input ../extras/${DATASET_NAME}/point_cloud/iteration_30000/point_cloud.ply \
        --output ../scenesplatoutputs/${DATASET_NAME}/
done