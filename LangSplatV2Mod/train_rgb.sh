python train.py \
    -s $DATASET_ROOT_PATH/$DATASET_NAME \
    -m output/${DATASET_NAME}_${INDEX} \
    --vq_layer_num 1 \
    --codebook_size 64 \
    --iterations 30000 \