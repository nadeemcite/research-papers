---
title: "GCN: Talk & Q&A"
parent: "067 GCN"
nav_order: 2
---
# GCN — Talks, Press, and Discussion

## Press & Blog Coverage

1. [**Graph Convolutional Networks**](https://tkipf.github.io/graph-convolutional-networks/), Thomas Kipf's blog. The first author's explanation of the model, including the karate club example.

2. [**tkipf/gcn**](https://github.com/tkipf/gcn), GitHub. The authors' TensorFlow implementation of the paper.

3. [**OpenReview forum for the ICLR 2017 paper**](https://openreview.net/forum?id=SJU4ayYgl), OpenReview. The reviews and discussion of the conference submission.

4. [**GCNConv in PyTorch Geometric**](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html), documentation. A library layer that implements the paper's propagation rule.

## Q&A (answers from the paper)

**Q1: Why not just add a graph smoothness penalty to the loss?**
That approach assumes connected nodes are likely to share the same label. The authors note this "might restrict modeling capacity, as graph edges need not necessarily encode node similarity", so they put the graph into the model f(X, A) instead (Section 1).

**Q2: Where does the propagation rule come from?**
From spectral graph convolutions. The paper truncates a Chebyshev approximation of the filter to first order, uses one parameter per filter, and then applies the renormalisation trick Ã = A + I, D̃^(−1/2) Ã D̃^(−1/2) (Sections 2.1–2.2, Eqs. 3–8).

**Q3: Why the renormalisation trick?**
The operator I + D^(−1/2) A D^(−1/2) has eigenvalues in [0, 2], so applying it repeatedly "can therefore lead to numerical instabilities and exploding/vanishing gradients" in a deep model (Section 2.2).

**Q4: How well did it do?**
Accuracy of 70.3% on Citeseer, 81.5% on Cora, 79.0% on Pubmed and 66.0% on NELL, above all baselines in Table 2, including Planetoid (64.7, 75.7, 77.2, 61.9) (Section 6.1, Table 2).

**Q5: Does a deeper GCN help?**
In the paper's depth study, the best results came from 2 or 3 layers, and models deeper than 7 layers were hard to train without residual connections (Appendix B, Figure 5).

**Q6: What are its limitations?**
Full-batch training needs memory linear in the dataset size; the model does not naturally support edge features and is limited to undirected graphs; and it assumes locality and equal importance of self-connections and neighbours (Section 7.2).

## Common Misconceptions

1. **"GCN needs an eigendecomposition of the Laplacian."**
   *Correction:* the first-order approximation removes it. One layer is a sparse matrix product with cost linear in the number of edges (Section 2.2, Section 3.2).

2. **"The loss uses every node."**
   *Correction:* the cross-entropy is summed only over labelled nodes (Section 3.1, Eq. 10). All nodes take part in the forward pass. The first version of this notebook got this wrong in its backward pass, and every node ended up in the same class.

3. **"More layers are always better."**
   *Correction:* the paper's best results used 2 or 3 layers (Appendix B).

4. **"The notebook shows the paper's normalisation is best."**
   *Correction:* on the 34-node karate club graph, plain A + I scored 0.9286 on unlabelled nodes against 0.8214 for the paper's matrix, in one run. The paper's comparison is on citation datasets averaged over 100 runs (Section 6.2, Table 3).

## Real Citations

- Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. ICLR 2017. arXiv:1609.02907.
- Defferrard, M., Bresson, X., & Vandergheynst, P. (2016). Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering. NIPS 2016. (Chebyshev filters that the GCN simplifies)
- Hammond, D. K., Vandergheynst, P., & Gribonval, R. (2011). Wavelets on graphs via spectral graph theory. Applied and Computational Harmonic Analysis, 30(2). (Chebyshev approximation of spectral filters)
- Yang, Z., Cohen, W., & Salakhutdinov, R. (2016). Revisiting Semi-Supervised Learning with Graph Embeddings. ICML 2016. (Planetoid; dataset splits and baselines)
- Zachary, W. W. (1977). An information flow model for conflict and fission in small groups. Journal of Anthropological Research, pp. 452–473. (Karate club network)
