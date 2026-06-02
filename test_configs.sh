#!/bin/bash

set -e

DATASET="lmo"

run_exp() {
  echo "===== Running: $* ====="
  "$@" || echo "⚠️  Command failed, continuing..."
}


#run_exp python test/wipe_onboarding.py --dataset "$DATASET" --force
#DATASET="tless"
run_exp python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 256 --layer_index 9 --alpha 25 --delta 60
#run_exp python test/postprocess_cnos_w_conf.py --dataset "$DATASET"
run_exp python test/test_cnos_prior.py --dataset "$DATASET" --no-refine
#run_exp python test/test_gt_prior.py --dataset "$DATASET" --no-refine
#run_exp python test/wipe_onboarding.py --dataset "$DATASET" --force

#DATASET="tudl"
#run_exp python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 256 --layer_index 9 --alpha 25 --delta 60
#run_exp python test/postprocess_cnos_w_conf.py --dataset "$DATASET"
#run_exp python test/test_cnos_prior.py --dataset "$DATASET" --no-refine
#run_exp python test/test_gt_prior.py --dataset "$DATASET" --no-refine
#run_exp python test/wipe_onboarding.py --dataset "$DATASET" --force

#DATASET="icbin"
#run_exp python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 256 --layer_index 9 --alpha 25 --delta 60
#run_exp python test/postprocess_cnos_w_conf.py --dataset "$DATASET"
#run_exp python test/test_cnos_prior.py --dataset "$DATASET" --no-refine
#run_exp python test/test_gt_prior.py --dataset "$DATASET" --no-refine
#run_exp python test/wipe_onboarding.py --dataset "$DATASET" --force

#DATASET="ycbv"
#run_exp python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 256 --layer_index 9 --alpha 25 --delta 60
#run_exp python test/postprocess_cnos_w_conf.py --dataset "$DATASET"
#run_exp python test/test_cnos_prior.py --dataset "$DATASET" --no-refine
#run_exp python test/test_gt_prior.py --dataset "$DATASET" --no-refine
#run_exp python test/wipe_onboarding.py --dataset "$DATASET" --force

#DATASET="itodd"
#run_exp python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 256 --layer_index 9 --alpha 25 --delta 60
#run_exp python test/postprocess_cnos_w_conf.py --dataset "$DATASET"
#run_exp python test/test_cnos_prior.py --dataset "$DATASET" --no-refine
#run_exp python test/wipe_onboarding.py --dataset "$DATASET" --force

#DATASET="tless"
#run_exp python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 256 --layer_index 9 --alpha 25 --delta 60
#run_exp python test/postprocess_cnos_w_conf.py --dataset "$DATASET"
#run_exp python test/test_cnos_prior.py --dataset "$DATASET" --no-refine
#PCA ABLATION
#Small dino, PCA 64
#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov3-vits16-pretrain-lvd1689m --pca 64
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#Small dino, PCA 128
#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov3-vits16-pretrain-lvd1689m --pca 128
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#Small dino, PCA None
#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov3-vits16-pretrain-lvd1689m 
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#Base dino, PCA 128
#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov3-vitb16-pretrain-lvd1689m --pca 128
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#Base dino, PCA 256
#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov3-vitb16-pretrain-lvd1689m --pca 256
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#Base dino, PCA None
#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov3-vitb16-pretrain-lvd1689m
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#Dino v2
#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-small
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-small --pca 128
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 256
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#LAYER INDEX ABLATION
#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov3-vits16-pretrain-lvd1689m --layer_index 9 --pca 128
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov3-vits16-pretrain-lvd1689m --layer_index 11 --pca 128
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov3-vitb16-pretrain-lvd1689m --layer_index 9 --pca 256
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov3-vitb16-pretrain-lvd1689m --layer_index 11 --pca 256
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-small --pca 128 --layer_index 9
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 256 --layer_index 9
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#Number of templates Ablation
#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-small --pca 128 --layer_index 9 --alpha 15 --delta 45
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-small --pca 128 --layer_index 9 --alpha 30 --delta 45
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-small --pca 128 --layer_index 9 --alpha 30 --delta 60
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-small --pca 128 --layer_index 9 --alpha 45 --delta 45
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-small --pca 128 --layer_index 9 --alpha 45 --delta 60
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 128 --layer_index 9
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 256 --layer_index 9 --alpha 30 --delta 45
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 256 --layer_index 9 --alpha 25 --delta 60
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

#python test/onboarding.py --dataset "$DATASET" --dino_model facebook/dinov2-base --pca 128 --layer_index 9 --alpha 30 --delta 45
#python test/test_cnos_prior.py --dataset "$DATASET" --no-refine

