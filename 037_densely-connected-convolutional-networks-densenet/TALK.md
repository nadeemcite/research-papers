---
title: "DenseNet: Talk & Q&A"
parent: "037 DenseNet"
nav_order: 2
---
# DenseNet — Talks, Press, and Discussion

## Press & Blog Coverage

1. [**liuzhuang13/DenseNet**](https://github.com/liuzhuang13/DenseNet), GitHub. The authors' code and pre-trained models, linked from the paper's abstract. Its README lists the paper as "CVPR 2017, Best Paper Award".

2. [**DenseNet**](https://pytorch.org/vision/main/models/densenet.html), torchvision documentation. Pre-trained DenseNet-121, -161, -169 and -201 models in PyTorch.

3. [**Densely Connected Convolutional Networks**](https://openaccess.thecvf.com/content_cvpr_2017/html/Huang_Densely_Connected_Convolutional_CVPR_2017_paper.html), CVPR 2017 open-access page.

## Q&A (answers from the paper)

**Q1: How is DenseNet different from ResNet?**
A: ResNet adds a layer's input to its output (x_ℓ = H_ℓ(x_{ℓ−1}) + x_{ℓ−1}). DenseNet concatenates the outputs of all earlier layers and feeds them to the next layer (x_ℓ = H_ℓ([x_0, …, x_{ℓ−1}])). The paper argues that summation may impede the flow of information (Section 3, Eqs. 1 and 2).

**Q2: Why does it need fewer parameters?**
A: Each layer can read all earlier feature maps, so it does not have to relearn them, and the layers can be very narrow, e.g. 12 filters per layer (Section 1). DenseNet-BC needed about 1/3 of the parameters of a pre-activation ResNet for the same CIFAR-10+ accuracy (Section 5, Figure 4).

**Q3: What is the growth rate?**
A: The number of feature maps k each layer adds. Layer ℓ has k₀ + k(ℓ−1) input maps. The paper views the maps as a global state that each layer adds k maps to (Section 3).

**Q4: What do "B" and "C" mean in DenseNet-BC?**
A: B is the bottleneck: a 1×1 convolution producing 4k maps before each 3×3 convolution. C is compression: transition layers keep only a fraction θ = 0.5 of the maps (Section 3).

**Q5: Why does dense connectivity help training?**
A: One explanation is implicit deep supervision: through the short connections, every layer gets direct supervision from the single classifier through at most two or three transition layers (Section 5).

**Q6: How did it do on ImageNet?**
A: DenseNet-121 had 25.02% top-1 error with a single crop (Table 3). A DenseNet-201 with 20M parameters matched the validation error of a 101-layer ResNet with more than 40M parameters (Section 4.4).

## Common Misconceptions

1. **"Every layer in the network connects to every other layer."** The dense connections are only inside a dense block, where feature maps have the same size; transition layers with pooling sit between blocks (Section 3).

2. **"DenseNet is just ResNet with more shortcuts."** The inputs are concatenated, not summed, which the paper says leads to substantially different behaviour, such as feature reuse and more compact models (Section 5).

3. **"Fewer parameters means less memory."** The paper notes that a naive implementation can be memory-inefficient on GPUs and points to a separate technical report on a memory-efficient implementation (Section 4.2).

4. **"A small DenseNet trained briefly shows DenseNet's accuracy."** In [this repo's notebook](solution.ipynb), a 12-layer DenseNet-BC trained for 4 epochs reached 70.93% test accuracy (29.07% error), far from the paper's 4.51% error after 300 epochs. See its Summary.

## Real Citations

1. Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). *Densely Connected Convolutional Networks.* CVPR 2017. [arXiv:1608.06993](https://arxiv.org/abs/1608.06993)

2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) The ResNet whose summed shortcuts DenseNet replaces with concatenation (Section 3).

3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Identity Mappings in Deep Residual Networks.* ECCV 2016. [arXiv:1603.05027](https://arxiv.org/abs/1603.05027) The pre-activation ResNet that DenseNet's composite function follows and is compared with (Section 3, Table 2).

4. Huang, G., Sun, Y., Liu, Z., Sedra, D., & Weinberger, K. Q. (2016). *Deep Networks with Stochastic Depth.* ECCV 2016. [arXiv:1603.09382](https://arxiv.org/abs/1603.09382) The paper relates its dense connections to stochastic depth (Section 5).

5. Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). *Training Very Deep Networks* (Highway Networks). NIPS 2015. [arXiv:1507.06228](https://arxiv.org/abs/1507.06228) One of the first architectures to train networks with more than 100 layers, using bypass paths (Section 2).

**Citation count:** about 59,700 ([OpenAlex](https://openalex.org/W2963446712), 59,686 when checked on 3 December 2026).
