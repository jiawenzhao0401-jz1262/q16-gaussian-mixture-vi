# Optimization Guarantees for Joint Mean–Variance Updates in Isotropic Gaussian-Mixture Variational Inference

**STAT 588: Data Mining | Fall 2026**

*Research Question Q16 — Bayesian Learning*

---

## Abstract

Variational inference (VI) is a widely used approach for approximating complex probability distributions through optimization. Gaussian mixture models offer a flexible variational family that can represent multimodal distributions while maintaining computational tractability.

Recent work has proposed optimization schemes that jointly update the component means and variances of isotropic Gaussian mixtures. Although these methods demonstrate promising empirical performance, their theoretical optimization guarantees remain insufficiently understood, particularly when gradients are estimated using Monte Carlo sampling.

This project investigates whether such stochastic joint updates can be guaranteed to remain stable and achieve approximate stationarity with high probability over a finite optimization horizon. We focus on two variance-update schemes: isotropic Bures–Wasserstein (IBW) updates and entropic mirror descent (MD).

Our central challenge is to understand the interaction between stochastic gradient noise, component-specific variance dynamics, and the nonconvex mixture objective.

## 1. Background and Motivation

### 1.1 Variational Inference

Variational inference approximates a target probability distribution with a more tractable distribution selected from a parameterized family.

Let the target distribution be

\[
\pi(x) \propto \exp(-V(x)),
\]

where \(V(x)\) is a potential function.

The goal is to find a variational distribution \(q_\phi\) that minimizes the Kullback–Leibler (KL) divergence:

\[
\min_\phi D_{\mathrm{KL}}(q_\phi\|\pi).
\]

This transforms approximate Bayesian inference into an optimization problem.

### 1.2 Isotropic Gaussian Mixtures

Instead of approximating the target with a single Gaussian, we consider an equally weighted mixture of isotropic Gaussian components:

\[
q_\phi(x)=\frac{1}{N}\sum_{j=1}^{N}
\mathcal{N}(x\mid m_j,\epsilon_j I_d),
\]

where:

- \(N\) is the number of mixture components;
- \(m_j\in\mathbb{R}^d\) is the mean of component \(j\);
- \(\epsilon_j>0\) is its scalar variance;
- \(I_d\) is the \(d\)-dimensional identity matrix.

Each component has an isotropic covariance matrix, meaning that its variance is shared across all coordinates. Different components can nevertheless have different means and variances.

This representation provides a compromise between the flexibility of Gaussian mixtures and the computational efficiency of isotropic covariance structures.

### 1.3 Joint Mean–Variance Optimization

The optimization problem involves updating two types of parameters:

1. Component means, which determine the locations of the Gaussian components.
2. Component variances, which determine their spatial spread.

The original paper proposes two approaches for updating the variances while jointly optimizing the means:

- Isotropic Bures–Wasserstein (IBW) updates.
- Entropic mirror descent (MD) updates.

These methods use different geometries for variance optimization and are designed to preserve nonnegative or positive variances.

However, preserving positivity at an individual update does not automatically establish long-term stability or convergence.

## 2. The Research Problem

Our project focuses on a specific theoretical question:

**Can we establish finite-horizon, high-probability optimization guarantees for stochastic joint mean–variance updates in isotropic Gaussian-mixture variational inference?**

More specifically, consider the algorithms using Monte Carlo gradient estimates, a fixed batch size, and a constant step size.

We want to determine whether, for a suitable step size and a finite number of iterations chosen before sampling, the following properties can hold with arbitrarily high probability:

- **Bounded means:** The component means remain within a deterministic bounded region.
- **Variance stability:** Every component variance stays bounded away from zero and infinity.
- **Approximate stationarity:** The average joint stationarity residual over the optimization trajectory becomes smaller than a prescribed accuracy.

The stationarity criterion is based on the joint parameter gradient:

\[
\|\nabla_\phi F(\phi_t)\|^2,
\]

where \(F(\phi)=D_{\mathrm{KL}}(q_\phi\|\pi)\).

Importantly, stationarity does not imply global optimality. Our objective is to establish optimization guarantees for the iterates, not necessarily to identify a global minimizer.

We focus on finite-horizon guarantees rather than requiring stability uniformly over an infinite number of iterations.

## 3. Why Is This Problem Difficult?

Several interacting challenges make this problem theoretically nontrivial.

### 3.1 Interactions Between Mixture Components

Unlike independent Gaussian optimization problems, the mixture objective couples all components through the mixture density.

Changing one component can affect the gradients associated with every other component.

Consequently, results established for a single Gaussian cannot be directly transferred to the mixture setting.

### 3.2 Stochastic Gradient Noise

The parameter gradients are expectations that are approximated using Monte Carlo samples.

Although the resulting estimators are conditionally unbiased under suitable integrability conditions, unbiasedness alone does not guarantee stable optimization.

Random fluctuations can potentially push the iterates into regions where the gradients become poorly behaved.

### 3.3 Variance Collapse and Explosion

The variance parameters must remain strictly positive and finite.

The two update schemes have different stability properties:

- The IBW update uses a squared multiplicative factor. It preserves nonnegativity, but the updated variance can equal zero.
- The MD update uses an exponential multiplicative factor and remains positive for finite gradient estimates. However, positivity does not guarantee that the variance stays bounded away from zero or infinity.

Therefore, establishing variance stability requires more than checking whether each update preserves positivity.

### 3.4 Nonconvexity of the Mixture Objective

The KL objective is generally nonconvex with respect to the mixture parameters.

Standard convex optimization arguments therefore cannot be applied directly. A more appropriate target is a bound on the average squared gradient norm.

## 4. What Is Already Known?

Several existing studies provide important theoretical foundations, but none directly resolves our full problem.

### 4.1 Continuous-Time Guarantees for a Single Gaussian

Petit-Talamon et al. (2025) study variational inference with mixtures of isotropic Gaussians.

For a single isotropic Gaussian under a strongly convex target potential, they establish existence of the continuous-time Bures–Wasserstein flow and exponential decrease of the KL objective.

However, this result does not cover interacting mixture components, discrete-time updates, or Monte Carlo gradient noise.

### 4.2 Fixed-Variance Gaussian Mixtures

Huix et al. (2024) establish theoretical guarantees for variational inference using Gaussian mixtures with a common fixed variance.

Under smoothness assumptions and a bound on the second moments of the iterates, they derive a descent inequality and an averaged gradient bound.

However, the variance is not optimized, gradients are exact, and the boundedness condition is assumed rather than established for the stochastic joint updates considered here.

### 4.3 Related Wasserstein Optimization Methods

Other recent work studies Gaussian interacting particles and connections between parametric optimization and Wasserstein gradient flows.

These results provide useful mathematical perspectives, but they do not establish finite-batch high-probability guarantees for the explicit stochastic recursions in our problem.

## 5. The Research Gap

The central gap is the absence of a theoretical result that simultaneously addresses:

1. Joint optimization of component-specific means and variances.
2. Interactions among components within a single mixture KL objective.
3. Discrete-time updates using Monte Carlo gradient estimates.
4. Variance stability without imposing artificial bounds or modifying the original algorithms.
5. Approximate stationarity with high probability over a finite horizon.

In particular, assuming that all iterates remain bounded would bypass one of the most important parts of the problem.

Similarly, adding clipping or projection could stabilize the updates, but it would change the original algorithms and would need to be analyzed as a separate method.

Our objective is to understand the raw update rules without introducing such modifications.

## 6. Potential Research Approaches

We are considering three complementary directions.

### Approach A: Localization and Concentration Analysis

The primary direction is to analyze the stochastic process up to its first exit from a sufficiently large bounded region.

The general strategy is:

1. Identify a suitable objective sublevel set.
2. Establish bounds on the gradients and relevant moments within this region.
3. Derive concentration inequalities for the Monte Carlo gradient estimates.
4. Control the probability that stochastic updates leave the region during the finite optimization horizon.
5. Combine stability and descent arguments to establish an average stationarity bound.

The key difficulty is that the region cannot simply be assumed invariant. Its stability must be proved probabilistically.

### Approach B: Direct Analysis of Variance Dynamics

A second direction is to study the variance recursions directly.

We aim to understand whether the update dynamics can approach zero variance or produce arbitrarily large variances.

This analysis may reveal sufficient stability conditions or identify mechanisms that obstruct the desired guarantees.

### Approach C: Continuous-Time Approximation

A third direction is to investigate the small-step-size limit of the joint mean–variance updates.

This would extend existing continuous-time analyses to interacting mixture components and then quantify how closely the explicit stochastic recursions track the corresponding limiting dynamics.

Although mathematically interesting, this direction introduces additional challenges involving discretization and stochastic approximation.

## 7. Current Research Status

At this stage, our work has focused on understanding the original algorithms, formalizing the theoretical question, reviewing the related literature, and identifying the main obstacles to a rigorous guarantee.

Our current conclusions are:

- Existing continuous-time results do not directly address the stochastic discrete-time mixture setting.
- Existing fixed-variance mixture results do not address jointly optimized component-specific variances.
- Positivity-preserving updates do not by themselves establish variance stability.
- Expected-value guarantees for the raw Monte Carlo updates can fail, even in Gaussian-target examples, motivating a high-probability formulation.

Our primary proposed direction is to combine localization, concentration inequalities, and descent analysis, supported by a direct investigation of the variance dynamics.

**We have not yet established a complete positive or negative theorem for the original problem.** Determining whether the proposed guarantees hold, and under which conditions, remains the central research task.

## 8. Next Steps

The next stages of the project are:

1. Derive and verify the relevant mean and variance gradient expressions.
2. Study the exact and stochastic update dynamics under simple Gaussian targets.
3. Identify sufficient conditions for controlling the iterates within a bounded region.
4. Investigate concentration bounds for the Monte Carlo gradient estimates.
5. Determine whether the localization strategy can yield a rigorous finite-horizon stationarity guarantee.
6. If a positive result cannot be established, investigate whether a rigorous counterexample can rule out the proposed guarantee.

Computational experiments may help identify potential failure mechanisms and guide the theoretical analysis, but simulations alone cannot establish the desired theorem.

## 9. References

1. Petit-Talamon, M., Lambert, M., & Korba, A. (2025). *Variational Inference with Mixtures of Isotropic Gaussians*. arXiv:2506.13613v2.

2. Huix, T., Korba, A., Durmus, A. O., & Moulines, E. (2024). *Theoretical Guarantees for Variational Inference with Fixed-Variance Mixture of Gaussians*. Proceedings of ICML 2024. arXiv:2406.04012v2.

3. Borghi, G., & Carrillo, J. A. (2026). *Variational inference via Gaussian interacting particles in the Bures–Wasserstein geometry*. arXiv:2601.00632v2.

4. Caucheteux, P., Bonet, C., & Korba, A. (2026). *A Unifying View of Variational Generative Wasserstein Flows*. arXiv:2605.31369v1.

---

*This research blog documents the development of Q16 as part of the STAT 588 Data Mining course project, Fall 2026.*
