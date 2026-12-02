---
title: "SqueezeNet: Talk & Q&A"
parent: "036 SqueezeNet"
nav_order: 2
---
# TALK.md — SqueezeNet

## Press & Blog Coverage

1. [**SqueezeNet on Hugging Face Papers**](https://huggingface.co/papers/1602.07360), the paper's page on Hugging Face.

2. [**forresti/SqueezeNet**](https://github.com/forresti/SqueezeNet), GitHub. The authors' Caffe files and pretrained model (4.8 MB uncompressed). Its README also lists SqueezeNet v1.1, "which requires 2.4x less computation than SqueezeNet v1.0 without diminshing accuracy", and ports to MXNet, Chainer, Keras, TensorFlow, PyTorch and CoreML.

3. [**songhan/SqueezeNet-Residual**](https://github.com/songhan/SqueezeNet-Residual) and [**songhan/SqueezeNet-Deep-Compression**](https://github.com/songhan/SqueezeNet-Deep-Compression), GitHub. Pretrained models for the simple-bypass version and the compressed version described in the paper, released by co-author Song Han.

4. [**SqueezeNet in torchvision**](https://docs.pytorch.org/vision/main/models/squeezenet.html), PyTorch documentation. The `squeezenet1_0` and `squeezenet1_1` models with ImageNet weights.

5. [**SqueezeNext: Hardware-Aware Neural Network Design**](https://arxiv.org/abs/1803.10615), Gholami et al., 2018, with co-author Kurt Keutzer. A follow-up from the same Berkeley group that, per its abstract, matches AlexNet's ImageNet accuracy with 112× fewer parameters.

## Q&A (answers from the paper)

**Q1: Why make a CNN smaller instead of more accurate?**
A: For the same accuracy, a smaller CNN has three advantages: less communication between servers in distributed training, less data to send when updating a model over the air (an AlexNet update would be 240 MB), and a better chance of fitting on FPGAs and other chips with little memory (Section 1).

**Q2: What are the three design strategies?**
A: (1) Use mostly 1×1 filters instead of 3×3, since a 1×1 filter has 9× fewer parameters. (2) Reduce the number of input channels that the 3×3 filters see. (3) Downsample late in the network so that convolution layers work on large activation maps, which the authors expect to raise accuracy (Section 3.1). Strategies 1 and 2 cut parameters; strategy 3 aims to keep accuracy.

**Q3: What is a Fire module?**
A: A squeeze layer of 1×1 filters feeding an expand layer with a mix of 1×1 and 3×3 filters. It has three settings, s1x1, e1x1 and e3x3, and s1x1 is kept below e1x1 + e3x3 so that the squeeze layer limits the input channels to the 3×3 filters (Section 3.2, Figure 1). In SqueezeNet the squeeze ratio is 0.125, so every squeeze layer has 8× fewer filters than its expand layer (Section 5.1, footnote 8).

**Q4: How small is it, and how accurate?**
A: SqueezeNet is 4.8 MB with 57.5% top-1 and 80.3% top-5 accuracy on ImageNet, against AlexNet's 240 MB with 57.2% and 80.3%, so 50× smaller (Table 2). With Deep Compression (6-bit weights and 33% sparsity) it becomes 0.47 MB, 510× smaller than AlexNet, with the same accuracy (Section 4, Table 2).

**Q5: How do the bypass connections work?**
A: The paper's bypass was "Inspired by ResNet (He et al., 2015b)" (Section 6). The **simple bypass** adds an identity shortcut around fire3, 5, 7 and 9: for example, the input to fire4 becomes (output of fire2 + output of fire3). It only works where a module's input and output have the same number of channels, and it adds no parameters. The **complex bypass** adds shortcuts with a 1×1 convolution around the remaining Fire modules as well (Section 6, Figure 2).

**Q6: Which bypass worked better?**
A: The simple one. Top-1 accuracy went from 57.5% (no bypass) to 60.4% with the simple bypass at the same 4.8 MB, and to 58.8% with the complex bypass at 7.7 MB (Table 3). The authors suggest the bypass lets information flow around the narrow squeeze layers (Section 6).

## Common Misconceptions

1. **"SqueezeNet uses depthwise separable convolutions."** It uses ordinary 1×1 and 3×3 convolutions. The savings come from using mostly 1×1 filters and from the squeeze layers that reduce the channels going into the 3×3 filters (Sections 3.1 and 3.2).

2. **"The 0.5 MB size comes from the architecture alone."** The architecture gives 4.8 MB (50× smaller than AlexNet). Getting to 0.47 MB needs Deep Compression on top (Table 2).

3. **"SqueezeNet's bypass is the same as ResNet's 1×1 projection shortcuts."** The best version, the simple bypass, uses identity shortcuts only, around fire3, 5, 7 and 9. The version with 1×1 convolutions, the complex bypass, was less accurate (58.8% vs 60.4% top-1) and larger (Table 3). Plain SqueezeNet, the 57.5% model in Table 2, has no bypass at all.

4. **"Fewer parameters means the same accuracy on any task and training budget."** The paper's result is for full ImageNet training. In [this repo's notebook](solution.ipynb), after only 3 epochs on CIFAR-10, a simple CNN with 3.40 times as many parameters was 8.88 points more accurate than the best SqueezeNet version (60.17% vs 51.29%). The simple bypass did help, by 3.67 points. See its Summary.

## Real Citations

1. Iandola, F. N., Han, S., Moskewicz, M. W., Ashraf, K., Dally, W. J., & Keutzer, K. (2016). *SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size.* [arXiv:1602.07360](https://arxiv.org/abs/1602.07360)

2. Han, S., Mao, H., & Dally, W. J. (2016). *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding.* ICLR 2016. [arXiv:1510.00149](https://arxiv.org/abs/1510.00149) The compression applied on top of SqueezeNet.

3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) The inspiration for SqueezeNet's bypass connections.

4. Han, S., Pool, J., Narang, S., Mao, H., et al. (2017). *DSD: Dense-Sparse-Dense Training for Deep Neural Networks.* ICLR 2017. [arXiv:1607.04381](https://arxiv.org/abs/1607.04381) Used on SqueezeNet to raise its accuracy, as the paper notes (Section 7).

5. Howard, A. G., et al. (2017). *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications.* [arXiv:1704.04861](https://arxiv.org/abs/1704.04861) Compares against SqueezeNet in its Table 9.

6. Zhang, X., Zhou, X., Lin, M., & Sun, J. (2018). *ShuffleNet: An Extremely Efficient Convolutional Neural Network for Mobile Devices.* CVPR 2018. [arXiv:1707.01083](https://arxiv.org/abs/1707.01083) Compares against SqueezeNet in its Table 6.

**Citation count:** about 11,600 ([OpenAlex](https://openalex.org/W4394670654), 11,633 when checked on 30 November 2026).
