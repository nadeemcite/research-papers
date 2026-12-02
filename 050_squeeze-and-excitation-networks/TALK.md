---
title: "SENet: Talk & Q&A"
parent: "050 SENet"
nav_order: 2
---
# TALK — Squeeze-and-Excitation Networks

## Press & Blog Coverage

1. [**Squeeze-and-Excitation Networks (CVPR 2018)**](https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html), CVF Open Access. The conference version, by Jie Hu, Li Shen and Gang Sun. The arXiv version is the extended journal version accepted by TPAMI, which adds Samuel Albanie and Enhua Wu.

2. [**hujie-frank/SENet**](https://github.com/hujie-frank/SENet), GitHub. The authors' Caffe implementation and trained models, from Momenta and the University of Oxford. Its README notes "We set r=16 in all our models."

3. [**SENet on Hugging Face Papers**](https://huggingface.co/papers/1709.01507), the paper's page on Hugging Face.

4. [**Searching for MobileNetV3**](https://arxiv.org/abs/1905.02244), Howard et al., 2019. Adds squeeze-and-excitation to its building block, placed differently from SE-ResNet (its Section 3, Figure 4).

5. [**EfficientNet**](https://arxiv.org/abs/1905.11946), Tan & Le, 2019. Adds squeeze-and-excitation optimization to its baseline network (its Section 4).

## Q&A (answers from the paper)

**Q1: What problem do SE blocks address?**
A: A convolution mixes spatial and channel information inside a small local window. Most earlier work tried to improve the spatial part; this paper looks at the relationships between channels instead (Section 1). The authors note that the channel relationships a convolution learns are "implicit and local", and they want to model them explicitly using global information about the whole image (Section 3).

**Q2: How does an SE block work?**
A: First a *squeeze*: global average pooling turns each channel into one number, giving a vector z with one value per channel (Section 3.1). Then an *excitation*: two fully connected layers with a ReLU between them and a sigmoid at the end turn z into one weight between 0 and 1 per channel (Section 3.2, Eq. 3). Finally each channel of the feature map is multiplied by its weight (Section 3.2, Eq. 4).

**Q3: Why the bottleneck (C → C/r → C)?**
A: The paper uses a bottleneck "to limit model complexity and aid generalisation": the first layer reduces the channels by a ratio r, and the second brings them back (Section 3.2). It uses a sigmoid rather than a softmax so that several channels can be emphasised at once (Section 3.2).

**Q4: How was the reduction ratio r chosen?**
A: Table 10 tests SE-ResNet-50 with r = 2, 4, 8, 16 and 32. Top-1 error stays between 22.25% and 22.29% for r = 2 to 16, then rises to 22.72% at r = 32, while the parameter count falls from 45.7M (r = 2) to 28.1M (r = 16). The paper concludes that r = 16 "achieves a good balance between accuracy and complexity", and that one ratio for every layer may not be optimal (Section 6.1).

**Q5: Is SE-ResNet-50 as good as ResNet-101?**
A: Nearly. In Table 2, SE-ResNet-50 has 6.62% top-5 error against 7.48% for ResNet-50, "approaching" ResNet-101's 6.52% with about half the computation (3.87 vs 7.58 GFLOPs) (Section 5.1). SE-ResNet-101 (6.07%) beats the deeper ResNet-152 (6.34%).

**Q6: How expensive are SE blocks?**
A: For SE-ResNet-50, about 3.87 GFLOPs instead of 3.86, a 0.26% increase, and about 2.5 million extra parameters on top of ResNet-50's 25 million, about 10%. Most of the extra parameters are in the last stage; removing those SE blocks costs less than 0.1% top-5 error and cuts the increase to about 4% (Section 4).

## Common Misconceptions

1. **"SENet won the CVPR 2018 Best Paper Award."** It did not; the CVPR 2018 Best Paper was [Taskonomy](https://openaccess.thecvf.com/content_cvpr_2018/html/Zamir_Taskonomy_Disentangling_Task_CVPR_2018_paper.html) (Zamir et al.). What SENet did win was first place in the ILSVRC 2017 classification competition, with 2.251% top-5 error from an ensemble of SENets (Section 5.4).

2. **"SE blocks add a lot of computation."** For SE-ResNet-50 the computation goes from about 3.86 to 3.87 GFLOPs; the bigger cost is about 10% more parameters (Section 4).

3. **"r must be tuned carefully for each network."** Performance was robust over r = 2 to 16 for SE-ResNet-50, and r = 16 was used by default (Section 6.1, Table 10).

4. **"SE blocks only work in residual networks."** The paper adds them to Inception, VGG-16, MobileNet and ShuffleNet as well as ResNet and ResNeXt (Section 3.3, Tables 2 and 3).

5. **"Adding SE blocks always helps."** The paper reports gains in every comparison it ran, after full training (Section 5). In [this repo's notebook](solution.ipynb), a tiny 3-layer CNN trained for only 4 epochs on CIFAR-10 was not helped by SE blocks. See its Summary.

## Real Citations

1. Hu, J., Shen, L., & Sun, G. (2018). *Squeeze-and-Excitation Networks.* CVPR 2018, pp. 7132–7141. Extended version: Hu, J., Shen, L., Albanie, S., Sun, G., & Wu, E. (2019), TPAMI. [arXiv:1709.01507](https://arxiv.org/abs/1709.01507)

2. Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018). *CBAM: Convolutional Block Attention Module.* ECCV 2018. [arXiv:1807.06521](https://arxiv.org/abs/1807.06521) Adds a spatial attention map next to channel attention.

3. Hu, J., Shen, L., Albanie, S., Sun, G., & Vedaldi, A. (2018). *Gather-Excite: Exploiting Feature Context in Convolutional Neural Networks.* NeurIPS 2018. [arXiv:1810.12348](https://arxiv.org/abs/1810.12348) The authors' follow-up, which gathers context over a large spatial area.

4. Wang, Q., Wu, B., Zhu, P., Li, P., Zuo, W., & Hu, Q. (2020). *ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks.* CVPR 2020. [arXiv:1910.03151](https://arxiv.org/abs/1910.03151) Studies SENet's channel attention and argues that avoiding the dimensionality reduction matters.

5. Howard, A., et al. (2019). *Searching for MobileNetV3.* ICCV 2019. [arXiv:1905.02244](https://arxiv.org/abs/1905.02244)

6. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)

**Citation count:** about 45,200 for the CVPR version ([OpenAlex](https://openalex.org/W2752782242), 45,172 when checked on 2 December 2026), plus about 8,100 for the TPAMI version ([OpenAlex](https://openalex.org/W2963420686), 8,128).
