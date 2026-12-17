# model: 
# Small :    v1_small16_decorr_kprpe_splithead_unshared.yaml / v1_small16_kprpe_splithead_unshared.yaml
# Base  :   v1_base_decorr_kprpe_splithead_unshared.yaml / v1_base_kprpe_splithead_unshared.yaml

# loss_type:
# 'default', "decor", "decor_c", "decor_exc", "decor_final"

# decor_layers:
# [9,10,11] or [18,19,20,21,22,23]

# decor_weight
# 1

# dataset:
# configs/webface4m_ldmktheta_RA10.yaml / configs/ms1mv3_10k.yaml / configs/ms1mv3.yaml

# Partial fc
# partial_fc_sample100 / partial_fc_sample60

# sapiens config
# pipelines=configs/train_sapiensid_model_cls.yaml

# ----------------------------------------------------------
LIGHTING_TESTING=1 CUDA_VISIBLE_DEVICES=0 lightning run model \
    --strategy=ddp \
    --devices=1 \
    --precision="32-true" \
      train.py trainers.prefix=test_vit_s \
      trainers.num_gpu=1 \
      trainers.batch_size=16 \
      trainers.gradient_acc=1 \
      trainers.num_workers=1 \
      +trainers.loss_type='decor_final' \
      +trainers.decor_layers=[9,10,11] \
      +trainers.decor_weight=1 \
      trainers.precision='32-true' \
      trainers.float32_matmul_precision='high' \
      dataset=configs/ms1mv3_10k.yaml \
      data_augs=configs/gridsample_v2.yaml \
      models=vit_kprpe/configs/v1_small16_decorr_kprpe_splithead_unshared.yaml \
      pipelines=configs/train_keypoint_model_cls.yaml \
      aligners=configs/dfa.yaml \
      evaluations=configs/base.yaml \
      classifiers=configs/partial_fc_sample100.yaml \
      optims=configs/cosine_wd5_long.yaml \
      losses=configs/adaface.yaml \
      trainers.skip_final_eval=False
