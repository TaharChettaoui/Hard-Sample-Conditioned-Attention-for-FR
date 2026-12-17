# ViT-B
# model: 
# Small
# v1_small16_decorr_kprpe_splithead_unshared.yaml / v1_small16_kprpe_splithead_unshared.yaml
# Base
# v1_base_decorr_kprpe_splithead_unshared.yaml / v1_base_kprpe_splithead_unshared.yaml
# loss_type:'default', "decor", "decor_w", "decor_c"
# dataset=configs/webface4m_ldmktheta_RA10.yaml / dataset=configs/ms1mv3_10k.yaml
# decor_layers []
# ----------------------------------------------------------
LIGHTING_TESTING=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 lightning run model \
    --strategy=ddp \
    --devices=8 \
    --precision="32-true" \
      train.py trainers.prefix=40_vitb_16ah_kprpe_CenDec_webf4m_21to23 \
      trainers.num_gpu=8 \
      trainers.batch_size=128 \
      trainers.gradient_acc=1 \
      trainers.num_workers=8 \
      +trainers.loss_type='decor_c' \
      +trainers.decor_layers=[21,22,23] \
      trainers.precision='32-true' \
      trainers.float32_matmul_precision='high' \
      dataset=configs/webface4m_ldmktheta_RA10.yaml \
      data_augs=configs/gridsample_v2.yaml \
      models=vit_kprpe/configs/v1_base_decorr_kprpe_splithead_unshared_keep.yaml \
      pipelines=configs/train_keypoint_model_cls.yaml \
      aligners=configs/dfa.yaml \
      evaluations=configs/base.yaml \
      classifiers=configs/partial_fc_sample100.yaml \
      optims=configs/cosine_wd5_long.yaml \
      losses=configs/adaface.yaml \
      trainers.skip_final_eval=False
