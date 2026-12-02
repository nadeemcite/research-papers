---
title: "A3C: Talk & Q&A"
parent: "055 A3C"
nav_order: 2
---
# A3C — Talks, Press, and Discussion

## Press & Blog Coverage

1. [**OpenAI Baselines: ACKTR & A2C**](https://openai.com/index/openai-baselines-acktr-a2c/), OpenAI, August 2017. Describes A2C as a synchronous, deterministic variant of A3C that waits for every actor before updating, and reports that it performed as well as their asynchronous version.

2. [**A2C**](https://stable-baselines3.readthedocs.io/en/master/modules/a2c.html), Stable Baselines3 documentation. The library's A2C is described as a synchronous, deterministic variant of A3C.

3. [**Key Papers in Deep RL**](https://spinningup.openai.com/en/latest/spinningup/keypapers.html), OpenAI Spinning Up. Lists this paper (algorithm: A3C) among its key papers on policy gradients.

4. [**Asynchronous Methods for Deep Reinforcement Learning**](https://arxiv.org/abs/1602.01783), arXiv. The paper links videos of the trained agents: [TORCS driving](https://youtu.be/0xo1Ldx3L5Q), [MuJoCo control](https://youtu.be/Ajjc08-iPx8) and [Labyrinth mazes](https://youtu.be/nMR5mjCFZCw) (Sections 5.2 to 5.4).

## Q&A (answers from the paper)

**Q1: What is wrong with experience replay?**
A: It uses more memory and computation for every real interaction, and it needs off-policy algorithms that can learn from data made by an older policy (Section 1).

**Q2: How do parallel actor-learners replace replay?**
A: Actor-learners running in parallel are likely to be exploring different parts of the environment, so the combined updates are less correlated in time than those of a single agent. The paper therefore uses no replay memory (Section 4).

**Q3: Why run threads on one machine instead of many machines?**
A: Keeping the learners on one machine removes the cost of sending gradients and parameters, and allows Hogwild!-style updates without locks (Section 4).

**Q4: What does the entropy term do?**
A: Adding the policy's entropy to the objective improved exploration by discouraging early convergence to poor deterministic policies. Its weight was β = 0.01 for all Atari and TORCS experiments (Section 4, Supplementary Section 8).

**Q5: How much faster is it with more threads?**
A: Averaged over seven Atari games, A3C reached a fixed reference score 12.5× faster with 16 threads than with one (Table 2). The one-step Q-learning and Sarsa variants even showed superlinear speed-ups (Section 5.5).

**Q6: How good were the Atari results?**
A: After 4 days on 16 CPU cores, the A3C LSTM agent reached a mean human-normalised score of 623.0% over 57 games, against 121.9% for DQN after 8 days on a GPU (Table 1).

## Common Misconceptions

1. **"A3C needs GPUs or a cluster."** The paper's experiments ran on 16 CPU threads on a single machine with no GPU (Supplementary Section 8).

2. **"A3C is the same as A2C."** A2C is a later, synchronous variant that waits for all actors and then makes one averaged update ([OpenAI, 2017](https://openai.com/index/openai-baselines-acktr-a2c/)). A3C's threads update the shared network at different times (Section 4). This repo's notebook is synchronous, so it is closer to A2C.

3. **"The paper is only about actor-critic."** It presents asynchronous versions of four algorithms: one-step Q-learning, one-step Sarsa, n-step Q-learning and advantage actor-critic (Section 4).

4. **"Asynchrony makes training fragile."** On five Atari games, A3C reached good scores over a wide range of learning rates and random initialisations (Section 5.6, Figure 2).

5. **"A small A3C run on CartPole will solve it."** In [this repo's notebook](solution.ipynb), 500 synchronous updates reached a greedy evaluation mean of 185.6 out of 500, so it did not solve the task. See its Summary.

## Real Citations

1. Mnih, V., Puigdomènech Badia, A., Mirza, M., Graves, A., Lillicrap, T. P., Harley, T., Silver, D., & Kavukcuoglu, K. (2016). *Asynchronous Methods for Deep Reinforcement Learning.* ICML 2016. [arXiv:1602.01783](https://arxiv.org/abs/1602.01783)

2. Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., & Riedmiller, M. (2013). *Playing Atari with Deep Reinforcement Learning.* [arXiv:1312.5602](https://arxiv.org/abs/1312.5602) DQN, the replay-based method A3C is compared with; its Atari network is the one A3C uses (Supplementary Section 8).

3. Nair, A., et al. (2015). *Massively Parallel Methods for Deep Reinforcement Learning* (Gorila). ICML Deep Learning Workshop. [arXiv:1507.04296](https://arxiv.org/abs/1507.04296) Uses many machines and a parameter server; A3C uses threads on one machine instead (Section 4).

4. Recht, B., Re, C., Wright, S., & Niu, F. (2011). *Hogwild!: A Lock-Free Approach to Parallelizing Stochastic Gradient Descent.* NIPS 2011. [arXiv:1106.5730](https://arxiv.org/abs/1106.5730) The lock-free update style A3C uses (Section 4).

5. Williams, R. J., & Peng, J. (1991). *Function Optimization Using Connectionist Reinforcement Learning Algorithms.* Connection Science, 3(3), 241–268. The source of the entropy regularisation term (Section 4).

**Citation count:** about 11,500 ([OpenAlex](https://openalex.org/W2260756217), 11,508 when checked on 3 December 2026).
