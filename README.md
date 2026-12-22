# Hard Sample-Conditioned Decorrelated Attention for Robust Face Recognition

Tahar Chettaoui,
Guray Ozgur,
Eduarda Caldeira,
Naser Damer,
Fadi Boutros

[[`Paper`](https://arxiv.org/abs/2610.41789)] [[`PDF`](https://arxiv.org/pdf/2610.41789)] [[`Poster`](assets/poster.pdf)] [[`Video`](https://www.youtube.com/watch?v=57QRPckoDKE&t)] *Accepted at WACV 2027*
### Abstract  

Multi-head attention in Vision Transformers (ViTs) allows independent attention patterns across heads, but without explicit regularization, heads may learn redundant patterns rather than complementary roles. Correlation-based penalties encourage head disentanglement, yet apply uniform regularization across all training samples. In face recognition (FR), hard samples whose embeddings lie close to competing identities are critical for optimization and generalization. Motivated by this, we propose ViT-HarDis, which conditions attention head disentanglement on sample difficulty: samples with high cosine similarity to negative class centers receive stronger head decorrelation, enforcing specialization where identity ambiguity is highest. Experiments show improvements over both the baseline and uniform disentanglement on most benchmarks. Our analysis shows that ViT-HarDis reduces the similarity of hard samples to competing class centers while decreasing interhead attention similarity, and that applying disentanglement only to the final transformer layers outperforms regularizing the entire network. Trained on WebFace4M, ViTHarDis achieves SOTA results among ViT-based methods on IJB-B, IJB-C, and TinyFace Rank-1, while achieving the best IJB-B and TinyFace results when trained on MS1MV3, improving FR without architectural modifications or additional inference cost

---
### Pretrained Models

| Backbone | Training Data | IJB-B (TAR@FAR=1e-4) | IJB-C (TAR@FAR=1e-4) | TinyFace (Rank-1) | Download |
|:---|:---|:---:|:---:|:---:|:---:|
| ViT-B-HarDis | MS1MV3 | 96.14 | 97.34 | 73.52 | [Link](https://drive.google.com/file/d/1vbTAPr-Xgvip-OTWndaJkfDqwNg0jEfQ/view?usp=sharing) |
| ViT-B-HarDis | WebFace4M | 95.84 | 97.24 | 75.97 | [Link](https://drive.google.com/file/d/16BrtbSd6krryNGLW1_AldD2JY1Z0c0Ut/view?usp=sharing) |

After downloading, place the checkpoints in `pretrained_models/` (see the folder layout below).

---

### Data Preparation

The models are trained on **MS1MV3** and **WebFace4M**. Download the datasets following the instructions of [CVLface](https://github.com/mk-minchul/CVLface), then set the dataset path in the corresponding config file:

```
configs/ms1mv3.yaml      # MS1MV3
```
<!-- TODO: add the WebFace4M config name and the exact key that holds the data path -->

The face aligner used by KP-RPE must be placed at:

```
pretrained_models/alignment/dfa_mobilenet/model.pt
```
<!-- TODO: add the download link for the aligner -->

---

### Installation

Tested on Linux with Python 3.10, PyTorch 2.1.2 and CUDA 12.1.

```bash
git clone https://github.com/TaharChettaoui/Hard-Sample-Conditioned-Attention-for-FR.git
cd Hard-Sample-Conditioned-Attention-for-FR

# 1. Create the environment
conda env create -f environment.yml
conda activate hardsample

# 2. Keep conda from switching to a non-CPython interpreter later
echo "python 3.10.*=*_cpython" >> $CONDA_PREFIX/conda-meta/pinned

# 3. Point the CUDA build tools to the environment
conda env config vars set CUDA_HOME=$CONDA_PREFIX
conda deactivate && conda activate hardsample

# 4. Build the KP-RPE CUDA kernel (once)
cd models/vit_kprpe/RPE/rpe_ops && python setup.py install && cd -
python -c "import torch, rpe_index_cpp; print('rpe_ops OK')"
```

If step 4 fails, the model still runs with a slower pure-PyTorch fallback, but training is noticeably slower.

---

### Acknowledgements

This code builds on [CVLface](https://github.com/mk-minchul/CVLface), including its KP-RPE ViT implementation, AdaFace loss and training pipeline. We thank the authors for making their code available.

### Citation

If you find this work useful, please cite:

```bibtex
@misc{chettaoui2026hardsampleconditioneddecorrelatedattention,
      title={Hard Sample-Conditioned Decorrelated Attention for Robust Face Recognition}, 
      author={Tahar Chettaoui and Guray Ozgur and Eduarda Caldeira and Naser Damer and Fadi Boutros},
      year={2026},
      eprint={2610.41789},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.41789}, 
}
```

### License

```
This project is licensed under the terms of the Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0) license.
Copyright (c) 2026 Fraunhofer Institute for Computer Graphics Research IGD Darmstadt
```
