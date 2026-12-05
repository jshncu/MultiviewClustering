# MultiviewClustering
#### Introduction
This package includes the proposed multi-view data clustering methods. The code shared in this repository implements the algorithms for the models proposed in the following papers. Welcome to use our models as the comparison methods in your papers. If you have any questions, you are welcome to send an email to me (jianshengwu@ncu.edu.cn). The source code for most of our published works is publicly available on GitHub. Should you be unable to locate the code for a specific work there, you can alternatively search for it on our Gitee repository (https://gitee.com/jshncu) or contact us via email for assistance.


#### 软件架构
1、Method 1：ADA-NMF
 Running the matlab script "MSRC_Demos.m" in the folder "ADA-NMF" will yield the clustering partition of the dataset MSRC_v1.

 **_ADA-NMF ( Asymmetric Deep Autoencoder-like Non-negative Matrix Factorization for Multi-view Clustering: https://doi.org/10.1016/j.engappai.2026.114235)_** 

@article{DNMF_ADANMF_Zhao_2026, title={ Asymmetric Deep Autoencoder-like Non-negative Matrix Factorization for Multi-view Clustering}, author={Zhao, Sang-Qi and Zeng, Qing-Peng and Wu, Jian-Sheng}, journal={Engineering Applications of Artificial Intelligence}, volume={170}, pages={114235}, year={2026}, publisher={Elsevier}, doi={https://doi.org/10.1016/j.engappai.2026.114235}, }

2、Method 2: MDRNMF 
  Running the matlab script "demo.m" in the folder "MDRNMF" will yield the clustering partition of the dataset BBCSport.

 **_MDRNMF (Multi-view Deep Reciprocal Nonnegative Matrix Factorization: https://doi.org/10.1016/j.engappai.2024.109508 )_** 

@article{DNMF_MDRNMF_Zhong_2025, title={Multi-view Deep Reciprocal Nonnegative Matrix Factorization}, author={Zhong, Bo and Wu, Jun-Yun and Wu, Jian-Sheng and Min, Weidong}, journal={Engineering Applications of Artificial Intelligence}, volume={139}, pages={109508}, year={2025}, publisher={Elsevier}, doi={10.1016/j.engappai.2024.109508}, }


3、Method 3: TNAGL
  Running the matlab script "UCI2_Demos.m" in the folder "TNAGL/Demos" will yield the clustering partition of the dataset BBCSport.

 **_TNAGL (Tensorized Noise-aware Anchor Graph Learning with Deep Complementary Information Propagation for Scalable Multi-view Clustering )_** 

@article{DNMF_TNAGL_Wu_2026, title={Tensorized Noise-aware Anchor Graph Learning with Deep Complementary Information Propagation for Scalable Multi-view Clustering}, author={Wu, Jian-Sheng and Zhao, Sang-Qi and Min, Weidong and Zheng, Wei-Shi}, journal={IEEE Transactions on Multimedia}, volume={28}, pages={10195-10204}, year={2026}, publisher={IEEE}, doi={https://doi.org/10.1109/TMM.2026.3700776}, }

4、Method 4: DCMGAL 
  Run the python script "main.m" in the folder "DCMGAL" to get the clustering result.

 **_DCMGAL (Dual Contrastive Learning with Graph Masking: A Self-Supervised Framework for Multi-View Clustering: https://doi.org/10.1016/j.neunet.2026.108894 )_** 

@article{DLMVC_DCMGAL_Wu_2026, title={Dual Contrastive Learning with Graph Masking: A Self-Supervised Framework for Multi-View Clustering}, author={Wu, Jian-Sheng and Wen-Ting, Li and Wu, Jun-Yun and Min, Weidong}, journal={Neural Networks}, volume={***}, pages={108894}, year={2026}, publisher={Elsevier}, doi={https://doi.org/10.1016/j.neunet.2026.108894}, }

5、Method 5: A2KGF

 **_A2KGF (Dual-level data-anchor association learning via k-partite graph factorization for multi-view clustering: https://doi.org/10.1016/j.patcog.2026.114010 )_** 
 
@article{MVC_A2KGF_Wu_2026,
title = {Dual-level data-anchor association learning via k-partite graph factorization for multi-view clustering},
journal = {Pattern Recognition},
volume = {180},
pages = {114010},
year = {2026},
issn = {0031-3203},
doi = {https://doi.org/10.1016/j.patcog.2026.114010},
author = {Jian-Sheng Wu and Yuan-Tong Cheng and Weidong Min and Wei-Shi Zheng},
}

