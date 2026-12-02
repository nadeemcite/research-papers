---
title: "036 SqueezeNet"
nav_order: 37
permalink: "/036_squeezenet/"
---
# SqueezeNet: AlexNet-level accuracy with 50× fewer parameters and <0.5 MB model size
![SqueezeNet banner](../assets/banners/036.jpg)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/nadymsazad/squeezenet)

- **Paper:** [SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size](https://arxiv.org/abs/1602.07360)
- **Authors:** Forrest N. Iandola, Song Han, Matthew W. Moskewicz, Khalid Ashraf, William J. Dally, Kurt Keutzer
- **Lab, year:** DeepScale & UC Berkeley / Stanford, 2016
- **Video:** [Watch the YouTube Short](https://youtube.com/shorts/EmjPSe_2Ux0) on [Backprop Daily](https://www.youtube.com/@BackpropDaily)

## Summary

SqueezeNet is an image-recognition network designed to be as small as possible while matching AlexNet's accuracy on ImageNet.

Its building block is the **Fire module**. A *squeeze* layer of 1×1 filters first cuts down the number of channels. An *expand* layer of 1×1 and 3×3 filters, side by side, then widens them again. Because the expensive 3×3 filters only see the squeezed channels, the module needs few parameters.

SqueezeNet stacks 8 Fire modules between a first convolution and a final 1×1 convolution, with no fully connected layers. It is 4.8 MB, 50× smaller than AlexNet, with 57.5% top-1 and 80.3% top-5 accuracy on ImageNet (AlexNet: 57.2% and 80.3%) (Table 2). Compressed with Deep Compression, it shrinks to 0.47 MB, 510× smaller than AlexNet, with the same accuracy (Table 2).

## What Problem Does It Solve

Imagine a recipe book that works well but is too heavy to carry. You could cut pages out of it afterwards (that is what model compression does), or you could write a shorter book from the start that keeps the important steps.

SqueezeNet does the second. A smaller network is easier to send to a car over the air, easier to train across many servers, and can fit on small chips with little memory (Section 1). The paper shows that a network designed to be small can be as accurate as AlexNet, and that it can still be compressed further afterwards.

## Core Idea

- **Strategy 1:** use mostly 1×1 filters instead of 3×3, because a 1×1 filter has 9× fewer parameters (Section 3.1).
- **Strategy 2:** reduce the number of input channels that the 3×3 filters see, using squeeze layers (Section 3.1).
- **Strategy 3:** downsample late in the network, so that most layers work on large activation maps, which the authors expect to raise accuracy (Section 3.1).
- **Fire module:** a squeeze layer (s1x1 filters, all 1×1) feeding an expand layer (e1x1 filters of 1×1 and e3x3 filters of 3×3, concatenated), with s1x1 < e1x1 + e3x3 (Section 3.2, Figure 1).

## Key Method Details

- **Architecture:** conv1 (7×7, 96 filters, stride 2), fire2 to fire9, then conv10 (1×1, 1,000 filters) and global average pooling. Max-pooling comes after conv1, fire4 and fire8. The number of filters grows from 128 (fire2) to 512 (fire9), and there are no fully connected layers (Section 3.3, Table 1, Figure 2).
- **Squeeze ratio:** SR = 0.125, so every squeeze layer has 8× fewer filters than its expand layer; half of the expand filters are 3×3 (Section 5.1, footnote 8).
- **Other details:** ReLU after squeeze and expand layers, 50% dropout after fire9, and a learning rate starting at 0.04 that decreases linearly during training (Section 3.3.1).
- **Size and accuracy:** 1,248,424 parameters (Table 1); 4.8 MB with 57.5% top-1 / 80.3% top-5; with Deep Compression (6-bit, 33% sparsity) 0.47 MB, 510× smaller than AlexNet, same accuracy (Table 2).
- **Bypass connections:** plain SqueezeNet has none. The *simple bypass* variant adds identity shortcuts around fire3, 5, 7 and 9, the modules whose input and output have the same number of channels; it adds no parameters. The *complex bypass* adds 1×1 convolution shortcuts around the other modules as well (Section 6, Figure 2).
- **Bypass results:** top-1, simple bypass: 57.5% → 60.4% (Table 3). The complex bypass reached 58.8% and grew the model to 7.7 MB (Table 3).
- **More squeeze, more accuracy:** raising SR to 0.75 increased top-5 accuracy from 80.3% (4.8 MB) to 86.0% (19 MB) (Section 5.2, Figure 3a).

### Simplifications in This Notebook

The notebook builds the Fire module from scratch in PyTorch and a SqueezeNet for CIFAR-10 (32×32 images, 10 classes). fire2–fire9 use the paper's filter counts and max-pooling comes after conv1, fire4 and fire8, as in the paper. conv1 is smaller (3×3, 64 filters, stride 1) and the final 1×1 convolution has 10 outputs instead of 1,000.

It trains two versions: plain SqueezeNet, and SqueezeNet with the paper's simple bypass around fire3, 5, 7 and 9. The complex bypass is not built. For comparison it trains a small standard CNN with 3 convolution layers and 2 fully connected layers; this is not AlexNet.

All three use the same settings: Adam, learning rate 0.001 with cosine annealing, batch size 256, for only 3 epochs. This is far shorter than real training, and not the paper's training setup.

### What the Notebook Result Shows

Both SqueezeNet versions have **727,626** parameters (the bypass adds none). The baseline CNN has **2,473,610**, 3.40 times as many.

After 3 epochs, plain SqueezeNet reached **47.62%** test accuracy, SqueezeNet with simple bypass **51.29%**, and the baseline **60.17%**. So the simple bypass helped by 3.67 points, in the same direction as the paper's Table 3. But SqueezeNet was **less accurate** than the larger baseline, by 8.88 points, so this short run does not show the paper's "same accuracy with fewer parameters" result. All three were still improving when training stopped.

## Influence

OpenAlex lists about 11,600 citations ([11,633 when checked on 30 November 2026](https://openalex.org/W4394670654)). [MobileNets](https://arxiv.org/abs/1704.04861) describes it as "Another small network" (its Section 2) and reports a reduced MobileNet that is 4% more accurate at about the same size with 22× less computation (its Section 4.2, Table 9). [ShuffleNet](https://arxiv.org/abs/1707.01083) also lists it in its complexity comparison (its Table 6). The same Berkeley group followed up with [SqueezeNext](https://arxiv.org/abs/1803.10615) (2018). Pretrained SqueezeNet models ship in [torchvision](https://docs.pytorch.org/vision/main/models/squeezenet.html), and the authors' Caffe model is on [GitHub](https://github.com/forresti/SqueezeNet).

---

## Resources

| File | Description |
|------|-------------|
| [README.md](README.md) | This overview — a 5-minute read covering the paper's summary, core idea, key method details, influence, and a plain-English explanation of the problem it solves |
| [solution.ipynb](https://nbviewer.org/github/nadeemcite/research-papers/blob/main/036_squeezenet/solution.ipynb) | From-scratch PyTorch implementation of the Fire module and a CIFAR-10 SqueezeNet, with and without simple bypass, compared with a small standard CNN |
| [CODE_ARCHITECTURE.md](CODE_ARCHITECTURE.md) | Section-by-section breakdown of the notebook — what each cell does, data flow, tensor shapes, and key design decisions |
| [TALK.md](TALK.md) | Press coverage, Q&A (answers from the paper), citations, and common misconceptions about the paper |
