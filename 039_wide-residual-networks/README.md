---
title: "039 Wide ResNet"
nav_order: 40
permalink: "/039_wide-residual-networks/"
---
# Wide Residual Networks
![Wide ResNet banner](../assets/banners/039.jpg)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/nadymsazad/wide-residual-networks)

- **Paper:** [Wide Residual Networks](https://arxiv.org/abs/1605.07146)
- **Authors:** Sergey Zagoruyko, Nikos Komodakis
- **Lab, year:** Université Paris-Est, École des Ponts ParisTech, 2016 (BMVC 2016)
- **Video:** [Watch the YouTube Short](https://youtube.com/shorts/euO2C2g9wqI) on [Backprop Daily](https://www.youtube.com/@BackpropDaily)

## Summary

The paper makes residual networks wider instead of deeper. A WRN-n-k has n layers and k times more channels per residual block than a standard ResNet. A 16-layer WRN-16-8 reached 4.27% error on CIFAR-10 and WRN-28-10 reached 4.00%, against 4.92% for the 1001-layer pre-activation ResNet (Section 3, Table 5). With dropout between the two convolutions of each block, WRN-28-10 reached 3.89% on CIFAR-10 (Section 3, Table 6), and the paper's best results were 3.8% on CIFAR-10 for WRN-40-10 and 1.54% on SVHN for WRN-16-8 (Table 9). WRN-40-4, at about the same accuracy as ResNet-1001, was 8 times faster to train (Section 3).

## What Problem Does It Solve

Very deep residual networks gain little from extra depth: "each fraction of a percent of improved accuracy costs nearly doubling the number of layers", and they suffer from "diminishing feature reuse", which makes them very slow to train (Abstract). Because gradients can flow through the identity shortcuts, many blocks may learn very little. The paper asks how wide residual blocks should be and shows that widening them is a more effective way to improve accuracy than adding depth (Section 1).

## Core Idea

Keep the pre-activation residual block (BN → ReLU → 3×3 conv → BN → ReLU → 3×3 conv, plus a shortcut) and multiply the number of channels in every block by a widening factor k. A WRN-n-k has an initial 3×3 convolution with 16 channels and three groups of N = (n − 4) / 6 blocks with 16k, 32k and 64k channels (Section 2, Table 1). With k = 1 it is a standard thin ResNet. Wide layers do more work per layer and run efficiently on GPUs.

## Key Method Details

- **Block type:** two 3×3 convolutions per block, B(3,3), which did as well as or better than the other block types tested (Sections 2.1 and 2.2).
- **Dropout:** inserted between the two convolutions, not on the shortcut, with probability 0.3 on CIFAR and 0.4 on SVHN chosen by cross-validation (Sections 2.4 and 3).
- **Training:** SGD with Nesterov momentum 0.9, learning rate 0.1 divided by 5 at epochs 60, 120 and 160, 200 epochs, weight decay 0.0005, batch size 128 (Section 3).
- **Speed:** on a Titan X, WRN-28-10 was 1.6 times faster than ResNet-1001 and 0.92 points more accurate on CIFAR-10 (Section 3).
- **Depth still matters a little:** at k = 8, WRN-40-8 lost accuracy to WRN-22-8 (Section 3).

### Simplifications in This Notebook

- **Short schedule:** 20 epochs with a one-cycle learning rate (peak 0.2), batch 256, label smoothing 0.1 and mixed precision on one Kaggle T4, instead of 200 epochs with step decay.
- **Small models:** seven WRNs from WRN-16-1 (0.18M parameters) to WRN-16-8 (10.96M); no WRN-28-10 and no ResNet-1001.
- **One seed per model,** no dropout experiment, CIFAR-10 only.
- **Lesion study** (switching off one block at a time, in the spirit of Veit et al., 2016) as a rough look at diminishing feature reuse; the paper does not do this.

### What the Notebook Result Shows

| Model | Parameters | Blocks | Test accuracy | Train time |
|---|---|---|---|---|
| WRN-16-1 | 0.18M | 6 | 88.78% | 58 s |
| WRN-28-1 | 0.37M | 12 | 89.60% | 96 s |
| WRN-40-1 | 0.56M | 18 | 90.09% | 135 s |
| WRN-52-1 | 0.76M | 24 | 90.40% | 175 s |
| WRN-16-2 | 0.69M | 6 | 91.76% | 92 s |
| WRN-16-4 | 2.75M | 6 | 93.02% | 195 s |
| WRN-16-8 | 10.96M | 6 | 94.17% | 527 s |

- **Width beat depth at a similar budget:** WRN-16-2 scored 1.67 points more than WRN-40-1 and 1.36 more than WRN-52-1, and trained 1.47 and 1.91 times faster.
- **Depth at width 1 helped little:** from 6 to 24 blocks, accuracy rose 1.62 points while training took 3 times as long.
- **Lesion study:** 3 of the 24 blocks in WRN-52-1 could each be removed for under 1 point (median drop 1.92 points); none of the 6 in WRN-16-8 could (median 77.44). This fits diminishing feature reuse, but the networks differ in more than depth.
- **Not the paper's numbers:** the best model's 94.17% (5.83% error) comes from a 20-epoch run with one seed; the paper's 3.89% for WRN-28-10 is not reproduced. Training times are from one run and vary by a few percent between runs.

## Influence

The authors' code and models are at [szagoruyko/wide-residual-networks](https://github.com/szagoruyko/wide-residual-networks). OpenAlex lists about 10,600 citations ([10,596 when checked on 3 December 2026](https://openalex.org/W2964137095)).

---

## Resources

| File | Description |
|------|-------------|
| [README.md](README.md) | This overview — a 5-minute read covering the paper's summary, core idea, key method details, influence, and a plain-English explanation of the problem it solves |
| [solution.ipynb](https://nbviewer.org/github/nadeemcite/research-papers/blob/main/039_wide-residual-networks/solution.ipynb) | From-scratch PyTorch WRN trained on real CIFAR-10 on a GPU: a width-vs-depth race over seven models, a lesion study, and prediction plots |
| [CODE_ARCHITECTURE.md](CODE_ARCHITECTURE.md) | Section-by-section breakdown of the notebook — what each cell does, data flow, tensor shapes, and key design decisions |
| [TALK.md](TALK.md) | Press coverage, Q&A (answers from the paper), citations, and common misconceptions about the paper |
