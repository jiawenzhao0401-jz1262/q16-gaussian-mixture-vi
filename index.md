# Optimization Guarantees for Joint Mean–Variance Updates in Isotropic Gaussian-Mixture Variational Inference

Welcome to my research blog for **Q16: Optimization Guarantees for Joint Mean–Variance Updates in Isotropic Gaussian-Mixture Variational Inference**.

## About This Project

This project investigates the theoretical optimization properties of variational inference with mixtures of isotropic Gaussian distributions.

We focus on the joint optimization of component means and variances, particularly under stochastic gradient updates using two geometric approaches:

- **Iterative Bures–Wasserstein (IBW) updates**
- **Mirror Descent (MD) updates**

## Research Question

Under what conditions can we establish finite-horizon, high-probability guarantees for the joint mean–variance updates?

In particular, we are interested in whether the iterates remain bounded, whether component variances stay away from zero and infinity, and whether the joint stationarity residual becomes sufficiently small.

## Research Progress

This blog will document:

1. Background and motivation
2. Mathematical formulation
3. Existing theoretical results
4. Optimization guarantees and challenges
5. Computational experiments
6. Discussion and conclusions

## Reference

Petit-Talamon, M., Lambert, M., & Korba, A. (2025). *Variational Inference with Mixtures of Isotropic Gaussians*. arXiv:2506.13613.

---

*This research blog is developed as part of the STAT 588 Data Mining course project.*
