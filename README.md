# AML Final Project
Final project code for Advanced Machine Learning course at UF. This code contains a light implementation of PHG-Net, a model described [here](https://openaccess.thecvf.com/content/WACV2024/papers/Peng_PHG-Net_Persistent_Homology_Guided_Medical_Image_Classification_WACV_2024_paper.pdf). 
This implementation specifically uses ResNet50 as the backbone and implements the PointNet Encoder as described in the paper.

Persistence diagrams are calculated prior to model training using the Gudhi Python package in the `gen_pd.py` file.

