# Deep-learning

# Few-Shot Image Classification with CLIP

 Fine-tuning the last transformer blocks of a CLIP encoder inside a Prototypical Network for 5-way 5-shot image classification.

 # Overview
 Standard classifiers need hundreds of labeled images per class and don't generalize to classes they never saw during training. This project tackles  few-shot classification instead: given only 5 labeled support images per class (5-way, 5-shot, 5-query episodes), classify new query images into one of the 5 classes.

The approach is a Prototypical Network (Snell et al., 2017) built on top of CLIP's ViT-B/32 visual encoder (Radford et al., 2021). Rather than using CLIP purely as a frozen feature extractor, the last 4 of its 12 transformer blocks — plus the final layer norm and image projection — are partially fine-tuned (19.0% of parameters, 28.7M / 151.3M), with several regularizers added to limit overfitting on so little per-class data.

# Repository structure

├── dataset.py            # FewShotImageDataset: loads images + labels from a CSV

├── episode_sampler.py    # EpisodeSampler: samples n-way/n-shot/n-query episodes

├── main_CLIP.ipynb        # Full pipeline: data, encoder, training, evaluation

├── data/

├── train.csv

├── images/

├── test_episodes_release.csv

├── best_model.pth         # Saved checkpoint (best validation accuracy)

└── submission.csv         # Predictions for my Kaggle test episodes

# Dataset
5,000 images across 250 classes (20 images per class).

Classes split into 200 (training) and 50 (validation), with no class overlap.

Episodes: 5 classes, 5 support images + 5 query images per class.

Test set (test_episodes_release.csv): 20 fixed episodes, 500 query predictions total.

