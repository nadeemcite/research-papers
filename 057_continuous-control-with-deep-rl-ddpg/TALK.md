---
title: "DDPG: Talk & Q&A"
parent: "057 DDPG"
nav_order: 2
---
# DDPG — Talks, Press, and Discussion

## Press & Blog Coverage

1. [**Deep Deterministic Policy Gradient**](https://spinningup.openai.com/en/latest/algorithms/ddpg.html), OpenAI Spinning Up. An explanation of DDPG with pseudocode and an implementation.

2. [**DDPG**](https://stable-baselines3.readthedocs.io/en/master/modules/ddpg.html), Stable Baselines3 documentation. A library implementation of the algorithm.

3. [**Continuous control with deep reinforcement learning**](https://arxiv.org/abs/1509.02971), arXiv. The paper, published at ICLR 2016.

## Q&A (answers from the paper)

**Q1: Why not just use DQN for continuous actions?**
A: In continuous action spaces, finding the greedy action needs an optimization over actions at every timestep, which is too slow with large networks and nontrivial action spaces (Section 3).

**Q2: How is the actor trained?**
A: By the deterministic policy gradient: the gradient of the critic's Q with respect to the action, passed back through the actor by the chain rule. Silver et al. (2014) proved this is the policy gradient (Section 3, Eq. 6).

**Q3: Why soft target networks?**
A: Updating Q with targets computed from the same network was prone to divergence. Slowly tracking copies (θ′ ← τθ + (1 − τ)θ′, τ = 0.001) make the targets change slowly. Both a target actor and a target critic were needed to train the critic consistently (Section 3, Supplementary Section 7).

**Q4: What does batch normalization add?**
A: Observations such as positions and velocities have different units and ranges. Batch normalization let one set of settings learn across tasks without scaling the inputs by hand (Section 3).

**Q5: Why Ornstein-Uhlenbeck noise?**
A: It gives exploration noise that is correlated in time, which explores well in physical systems with momentum. The paper used θ = 0.15 and σ = 0.2 (Section 3, Supplementary Section 7).

**Q6: Can it learn from pixels?**
A: Yes, for many tasks. In some simpler tasks, learning from pixels was just as fast as learning from the low-dimensional state (Abstract, Section 4).

## Common Misconceptions

1. **"The critic's Q values are always accurate."** On simple tasks like pendulum and cart-pole they were quite accurate, but on harder tasks the estimates were less accurate, though still useful for learning competent policies (Section 4, Figure 3).

2. **"DDPG has convergence guarantees."** With non-linear function approximators, convergence is not guaranteed (Section 3, Section 6).

3. **"DDPG needs very few episodes."** It used 20 times fewer steps than DQN on Atari, but the paper names the large number of training episodes as its main limitation (Section 6).

4. **"Any terminal flag will do."** In [this repo's notebook](solution.ipynb), an earlier run treated Pendulum's 200-step time limit as a real end of the episode and did not learn; storing only true terminal states fixed it. See its Summary.

## Real Citations

1. Lillicrap, T. P., Hunt, J. J., Pritzel, A., Heess, N., Erez, T., Tassa, Y., Silver, D., & Wierstra, D. (2016). *Continuous control with deep reinforcement learning.* ICLR 2016. [arXiv:1509.02971](https://arxiv.org/abs/1509.02971)

2. Silver, D., Lever, G., Heess, N., Degris, T., Wierstra, D., & Riedmiller, M. (2014). *Deterministic Policy Gradient Algorithms.* ICML 2014. The DPG algorithm that DDPG builds on (Section 3).

3. Mnih, V., et al. (2013). *Playing Atari with Deep Reinforcement Learning.* [arXiv:1312.5602](https://arxiv.org/abs/1312.5602) The source of the replay buffer (Section 3).

4. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). *Human-level control through deep reinforcement learning.* Nature, 518(7540), 529–533. [doi:10.1038/nature14236](https://doi.org/10.1038/nature14236) The source of the target network idea (Section 3).

5. Ioffe, S., & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* [arXiv:1502.03167](https://arxiv.org/abs/1502.03167) Used to handle inputs with different scales (Section 3).

6. Uhlenbeck, G. E., & Ornstein, L. S. (1930). *On the Theory of the Brownian Motion.* Physical Review, 36(5), 823. The noise process used for exploration (Section 3).

**Citation count:** about 18,600 ([OpenAlex](https://openalex.org/W2173248099), 18,561 when checked on 3 December 2026).
