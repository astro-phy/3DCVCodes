DATASET_ROOT_PATH=$1
DATASET_NAME=$2
INDEX=$3
TOPK=4

for level in 1 2 3
do
    python train.py \
        -s $DATASET_ROOT_PATH/$DATASET_NAME \
        -m output/${DATASET_NAME}_${INDEX} \
        --feature_level ${level} \
        --vq_layer_num 1 \
        --codebook_size 64 \
        --cos_loss \
        --topk $TOPK \
        --include_feature True \
        --start_checkpoint /output/chkpnt30000.pth
done


