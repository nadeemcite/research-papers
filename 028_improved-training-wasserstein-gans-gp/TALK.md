---
title: "WGAN-GP: Talk & Q&A"
parent: "028 WGAN-GP"
nav_order: 2
---
# WGAN-GP — Talks, Press, and Discussion

## Press & Blog Coverage

1. [**From GAN to WGAN**](https://lilianweng.github.io/posts/2017-08-20-gan/), Lilian Weng, August 2017. Explains GAN training problems and the Wasserstein GAN with weight clipping; it mentions the gradient penalty only briefly and leaves it for a later post.

2. [**igul222/improved_wgan_training**](https://github.com/igul222/improved_wgan_training), GitHub. The authors' official code, linked from the paper (Section 1 footnote).

3. [**Improved Training of Wasserstein GANs**](https://proceedings.neurips.cc/paper/2017/hash/892c3b1c6dccd52936e27cbd0ff683d6-Abstract.html), NIPS 2017 (now NeurIPS) proceedings page.

## Q&A (answers from the paper)

**Q1: What is wrong with weight clipping?**
A: It biases the critic towards much simpler functions, so the critic misses higher moments of the data (Section 3.1). Without careful tuning of the clipping value, gradients through a deep critic either vanish or explode (Section 3.2, Figure 1b).

**Q2: What does clipping do to the weights?**
A: It pushes them towards two values, the two ends of the clipping range. The gradient penalty does not (Figure 1b).

**Q3: Why penalise the gradient norm?**
A: A differentiable function is 1-Lipschitz if and only if its gradient norm is at most 1 everywhere. So the paper constrains the gradient norm of the critic's output with respect to its input directly, as a soft penalty (Section 4).

**Q4: Where is the penalty checked?**
A: At random points on straight lines between pairs of real and generated samples. The optimal critic has gradient norm 1 along such lines (Proposition 1), and checking everywhere is intractable (Section 4).

**Q5: Why no batch normalization in the critic?**
A: Batch norm makes the critic map a whole batch to a batch of outputs, but the penalty is on the gradient for each input on its own. The paper leaves batch norm out of the critic and recommends layer normalization instead (Section 4).

**Q6: Does it really train more architectures?**
A: Of 200 random architectures on 32×32 ImageNet, at an Inception-score threshold of 3.0, 110 trained with both the standard GAN and WGAN-GP, 88 only with WGAN-GP, 1 only with the standard GAN, and 1 with neither (Section 5.1, Table 2). On LSUN bedrooms, only WGAN-GP trained all six chosen architectures, including a 101-layer ResNet, with one shared set of settings (Section 5.2).

**Q7: How good were the image results?**
A: On CIFAR-10 the Inception score was 7.86 ± 0.07 unsupervised, state of the art at the time, and 8.42 ± 0.10 with labels (Table 3).

## Common Misconceptions

1. **"The penalty keeps the gradient norm below 1."** It is two-sided: it pushes the norm towards 1 from both sides. A one-sided version was also tested and gave the higher Inception score in 77 of 174 architectures against 100 for the two-sided one, a difference the paper says is not statistically significant (Section 4, Appendix C).

2. **"WGAN-GP's loss no longer tracks quality."** On LSUN bedrooms the negative critic loss converged as training went on, and on a 1,000-image MNIST subset the training and validation losses split apart when the critic overfit (Section 5.6).

3. **"Any normalization works with the penalty."** Batch normalization in the critic does not fit the per-sample penalty; layer normalization is recommended (Section 4).

4. **"WGAN-GP always beats weight clipping."** In [this repo's notebook](solution.ipynb), on a small 2D ring and 3,000 iterations, the clipped WGAN put 60.7% of its samples near a mode against 21.9% for WGAN-GP. See its Summary.

## Real Citations

1. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017). *Improved Training of Wasserstein GANs.* NIPS 2017 (now NeurIPS). [arXiv:1704.00028](https://arxiv.org/abs/1704.00028)

2. Arjovsky, M., Chintala, S., & Bottou, L. (2017). *Wasserstein GAN.* [arXiv:1701.07875](https://arxiv.org/abs/1701.07875) The WGAN with weight clipping that this paper improves (Section 2.2).

3. Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer Normalization.* [arXiv:1607.06450](https://arxiv.org/abs/1607.06450) Recommended in place of batch normalization in the critic (Section 4).

4. Radford, A., Metz, L., & Chintala, S. (2015). *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks* (DCGAN). [arXiv:1511.06434](https://arxiv.org/abs/1511.06434) One of the baselines in the architecture experiments (Section 5).

5. Mao, X., et al. (2016). *Least Squares Generative Adversarial Networks.* [arXiv:1611.04076](https://arxiv.org/abs/1611.04076) Another compared training method (Section 5.2).

**Citation count:** about 12,700 ([OpenAlex](https://openalex.org/W2605135824), 12,712 when checked on 3 December 2026).
