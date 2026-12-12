---
layout: default
title: Home
---

# Optimization Guarantees for Joint Mean–Variance Updates in Isotropic Gaussian-Mixture Variational Inference

**STAT 588: Data Mining — Fall 2026**

**Research project: Question 16**

---

## 1. Project Overview

Variational inference (VI) is a widely used approach to approximate complex probability distributions, particularly posterior distributions in Bayesian statistics. Gaussian-mixture variational families offer greater flexibility than a single Gaussian because they can represent multimodal distributions. However, optimizing a Gaussian mixture introduces additional challenges: the component means and variances interact through the mixture distribution, and the optimization problem is generally nonconvex.

This project studies the theoretical properties of optimization algorithms for variational inference using mixtures of isotropic Gaussian distributions. In particular, we focus on algorithms that jointly update component means and component variances using gradient-based methods and geometry-informed variance updates.

The central question is whether these joint updates admit meaningful optimization guarantees when gradients are estimated using Monte Carlo samples.

### Project objectives

The project is organized around three broad objectives:

1. Review the original isotropic Gaussian-mixture variational inference framework and explain its motivation, algorithms, and existing theoretical results.
2. Formulate the theoretical question concerning the stability and convergence behavior of joint mean–variance updates.
3. Investigate whether finite-horizon optimization guarantees can be established for the stochastic algorithms.

**Project scope and division of work:** This website first documents the original paper, research motivation, problem formulation, and related theoretical literature. The subsequent mathematical proofs, derivations, Python implementation, and computational experiments are separate contributions being undertaken by other members of the project team. Those sections will be added as the corresponding work is completed.

---

## 2. Background and Motivation

### 2.1 Variational inference

Suppose the target posterior distribution is $\pi(x)$, where $x\in\mathbb{R}^d$. In many Bayesian inference problems, the posterior density is known only up to a normalizing constant:

$$
\pi(x)\propto \exp(-V(x)).
$$

Directly sampling from or computing expectations under this distribution may be difficult. Variational inference addresses this problem by selecting a tractable family of distributions and finding the member that best approximates the target.

A common formulation minimizes the reverse Kullback–Leibler (KL) divergence:

$$
\min_{q\in\mathcal{Q}}
D_{\mathrm{KL}}(q\|\pi),
$$

where

$$
\begin{aligned}
D_{\mathrm{KL}}(q\|\pi)
&= \int q(x)\log\left(\frac{q(x)}{\pi(x)}\right)\,dx.
\end{aligned}
$$

Here, $\mathcal{Q}$ denotes a chosen variational family.

Unlike Markov chain Monte Carlo (MCMC), which constructs a sampling procedure to approximate the target distribution, variational inference turns the approximation problem into an optimization problem over the parameters of a tractable distribution. This can make VI computationally attractive, although the quality of the approximation depends on the expressiveness of the chosen variational family.

### 2.2 Why use Gaussian mixtures?

A single Gaussian distribution is often too restrictive for approximating a complex posterior. In particular, it cannot adequately represent multiple separated modes.

A Gaussian mixture provides a more flexible approximation:

$$
q(x)=\sum_{j=1}^{N}w_j
\mathcal{N}(x\mid m_j,\Sigma_j),
$$

where $w_j$ are mixture weights, $m_j$ are component means, and $\Sigma_j$ are component covariance matrices.

Different components can represent different regions or modes of the target distribution. This makes Gaussian mixtures attractive for approximating multimodal posterior distributions.

However, allowing every component to have a full covariance matrix can be computationally expensive. A full covariance matrix in $d$ dimensions has $O(d^2)$ entries, compared with only $O(d)$ entries for a mean vector.

### 2.3 Why isotropic Gaussian mixtures?

The original paper studies a more computationally efficient variational family: mixtures of isotropic Gaussian distributions with uniform weights.

The variational distribution is

$$
\begin{aligned}
q_{\phi}(x)
&= \frac{1}{N}
\sum_{j=1}^{N}
\mathcal{N}(x\mid m_j,\epsilon_j I_d),
\end{aligned}
$$


where:

- $N$ is the number of mixture components;
- $m_j\in\mathbb{R}^d$ is the mean of component $j$;
- $\epsilon_j>0$ is its scalar variance;
- $I_d$ is the $d$-dimensional identity matrix;
- $\phi=(m_1,\ldots,m_N,\epsilon_1,\ldots,\epsilon_N)$ denotes all variational parameters.

Each component has a spherical covariance matrix, $\epsilon_j I_d$. The variance is shared across the coordinates within a component, but different components may have different variances.

This restriction reduces the number of covariance parameters substantially. The overall parameter complexity scales as $O(N(d+1))$, rather than $O(Nd^2)$ for full covariance matrices.

The isotropic mixture therefore offers a compromise between:

- **Expressiveness:** multiple components can represent multimodal distributions.
- **Computational efficiency:** isotropic covariance matrices require fewer parameters and less memory.
- **Optimization structure:** the component means and scalar variances can be updated using specialized optimization geometries.

The central motivation is to retain much of the flexibility of Gaussian mixtures while making optimization more computationally manageable.

---

## 3. Review of the Original Paper

### 3.1 Paper information

**Petit-Talamon, M., Lambert, M., & Korba, A. (2025).**

*Variational Inference with Mixtures of Isotropic Gaussians.*

Advances in Neural Information Processing Systems (NeurIPS 2025).

- [NeurIPS paper page](https://papers.nips.cc/paper_files/paper/2025/hash/d551343f85fcf5e1a230fd393406306e-Abstract-Conference.html)
- [arXiv version](https://arxiv.org/abs/2506.13613)
- [OpenReview PDF](https://openreview.net/pdf?id=8gsAg9TqhK)

### 3.2 Main research question

The paper develops a variational inference framework based on mixtures of isotropic Gaussian distributions and proposes optimization algorithms for jointly updating the component means and variances.

The authors focus on the following problem:

How can we efficiently optimize an isotropic Gaussian-mixture approximation to a target distribution while preserving the desirable structure of the component covariance matrices?

The paper develops two approaches for updating the variance parameters, based on different geometries:

1. Bures-based optimization, leading to the isotropic Bures–Wasserstein (IBW) update.
2. Entropic mirror descent (MD), based on the Von Neumann entropy geometry.

Both approaches are combined with gradient descent updates for the component means.

### 3.3 Optimization objective

The objective is to minimize the reverse KL divergence between the variational distribution and the target distribution:


$$
\begin{aligned}
F(\phi)
&= D_{\mathrm{KL}}(q_{\phi}\|\pi).
\end{aligned}
$$

Because the mixture density depends on all component means and variances, the objective is generally coupled across components.

In other words, even though each component has its own parameters, changing one component can affect the objective contributions associated with the entire mixture.

### 3.4 Gradient expressions

The paper derives gradients with respect to each component mean and variance.

For the component mean $m_j$:


$$
\begin{aligned}
\nabla_{m_j}F(\phi)
&= \frac{1}{N}
\mathbb{E}_{X\sim\mathcal{N}(m_j,\epsilon_j I_d)}
\left[
\nabla\log\frac{q_{\phi}(X)}{\pi(X)}
\right].
\end{aligned}
$$



For the scalar variance $\epsilon_j$:

$$
\begin{aligned}
\nabla_{\epsilon_j}F(\phi)
&= \frac{1}{2N\epsilon_j}
\mathbb{E}_{X\sim\mathcal{N}(m_j,\epsilon_j I_d)}
\left[
(X-m_j)^{T}
\nabla\log\frac{q_{\phi}(X)}{\pi(X)}
\right].
\end{aligned}
$$



These expressions involve expectations under the individual Gaussian components. In practice, the expectations can be approximated using Monte Carlo samples.

An important feature is that the gradients depend on the full mixture density $q_{\phi}$. Therefore, the components are not independent optimization problems: their updates interact through the shared mixture objective.

### 3.5 Joint optimization algorithms

The paper combines ordinary gradient descent for the means with geometry-informed updates for the variances.

**Mean update**

The component means are updated using gradient descent:

$$
\begin{aligned}
m_j^{(t+1)}
&= m_j^{(t)}
&-
N\gamma\,
\widehat{\nabla_{m_j}F(\phi_t)},
\end{aligned}
$$


where $\gamma$ is the step size and the hat denotes a Monte Carlo estimate of the gradient.

**IBW variance update**

The isotropic Bures–Wasserstein approach gives the update

$$
\begin{aligned}
\epsilon_j^{(t+1)}
&= \left(
1-\frac{2N\gamma}{d}
\widehat{\nabla_{\epsilon_j}F(\phi_t)}
\right)^2
\epsilon_j^{(t)}.
\end{aligned}
$$


**Mirror descent variance update**

The entropic mirror descent approach gives

$$
\begin{aligned}
\epsilon_j^{(t+1)}
&= \epsilon_j^{(t)}
\exp\left(
-\frac{2N\gamma}{d}
\widehat{\nabla_{\epsilon_j}F(\phi_t)}
\right).
\end{aligned}
$$


The two variance updates use different geometries and have different numerical properties. In particular, the exponential form preserves strict positivity for finite updates when the initial variance is positive. The squared IBW factor is nonnegative; strict positivity requires that the factor itself not equal zero.

The paper's main contribution is not simply to apply ordinary gradient descent to all parameters. Instead, it uses different optimization geometries for the means and variances to exploit the structure of isotropic Gaussian distributions.

### 3.6 Numerical experiments and empirical motivation

The authors evaluate the proposed algorithms on synthetic examples and real-data Bayesian inference tasks. Their experiments compare the proposed isotropic methods with alternative approaches, including a method that updates full covariance matrices.

The experiments illustrate the practical trade-off between computational cost and approximation quality. Isotropic covariance structures substantially reduce memory and computational requirements, while the resulting approximation can remain competitive in terms of KL performance.

These experiments provide empirical motivation for the proposed algorithms. However, empirical performance does not by itself establish convergence or stability guarantees for the optimization procedures.

### 3.7 Theoretical contributions and limitations

It is important to distinguish the theoretical results that the original paper establishes from those that remain open.

The paper provides theoretical derivations and geometric interpretations of the proposed updates, including the construction of the IBW and MD schemes. It also discusses a convergence result in the single-Gaussian setting ($N=1$), under a strongly log-concave target assumption.

However, the general Gaussian-mixture setting is nonconvex. The paper does not establish a general finite-horizon stochastic optimization guarantee for jointly updating all component means and variances in the mixture setting.

The authors explicitly identify further theoretical guarantees for their schemes as future work. In particular, they highlight the need to study optimization guarantees when component variances are allowed to vary.

This distinction motivates the present project: the algorithms have a clear geometric foundation and encouraging empirical behavior, but their stochastic optimization properties in the general mixture setting require further analysis.

---

## 4. Research Problem Formulation

### 4.1 The central theoretical question

The project focuses on the optimization behavior of joint mean–variance updates when gradients are estimated using Monte Carlo samples.

At each iteration, the algorithm updates:

- all component means, $m_1,\ldots,m_N$;
- all component variances, $\epsilon_1,\ldots,\epsilon_N$.

The updates use stochastic gradient estimates rather than exact expectations.

This creates several theoretical challenges:

1. **Stochastic gradient noise:** Monte Carlo estimates fluctuate around their population gradients.
2. **Coupled components:** each component's gradient depends on the full mixture distribution.
3. **Nonconvexity:** the mixture KL objective is generally nonconvex.
4. **Variance stability:** variance parameters must remain in a meaningful positive and bounded range.
5. **Joint optimization:** stability of the mean updates alone does not establish stability of the complete parameter sequence.

### 4.2 Desired finite-horizon guarantee

The research question is whether a useful finite-horizon, high-probability optimization guarantee can be established for the joint updates.

Let $\phi_t$ denote the complete parameter vector at iteration $t$. The desired result concerns a finite run of $T$ iterations and seeks conditions under which, with high probability:

**Bounded means**

$$
\|m_{j,t}\|\leq M
$$

for all components and iterations in the run.

**Bounded variances**

$$
0<a\leq\epsilon_{j,t}\leq b<\infty
$$

for all components and iterations in the run.

**Small average joint stationarity residual**

$$
\frac{1}{T}
\sum_{t=0}^{T-1}
\|\nabla F(\phi_t)\|^2
\leq \delta,
$$

where $\delta>0$ is a prescribed accuracy level.

The constants $M$, $a$, and $b$ are deterministic finite bounds. The desired guarantee is to hold with probability at least $1-\eta$, for a specified confidence level.

The exact theorem statement must account for the target potential, initial conditions, Monte Carlo batch size, step size, and finite time horizon.

### 4.3 Why use a high-probability guarantee?

A guarantee in expectation can be problematic for stochastic updates involving unbounded Monte Carlo gradient estimates. Even when individual updates are well-defined, rare large stochastic gradients can produce heavy-tailed parameter behavior and may make certain expectations infinite.

A high-probability statement instead asks whether the algorithm behaves well on most sampling realizations over a specified finite run.

This is a meaningful way to study the practical stability of stochastic optimization algorithms without requiring every possible realization to remain well-behaved.

### 4.4 Scope of the guarantee

The target is a finite-horizon guarantee, not a claim that all iterates remain bounded for all time.

The desired stationarity statement concerns the average squared joint gradient norm across the run. It is not necessarily a last-iterate convergence result, and it does not imply that the algorithm finds a global minimizer.

The project formulation also distinguishes the raw stochastic updates from modified algorithms. The question concerns the stated updates themselves, rather than an algorithm that silently adds gradient clipping, projection, or component deletion.

---

## 5. Literature Review: Existing Theoretical Guarantees

The existing literature provides useful results for related but more restricted settings. The key issue is understanding which assumptions and algorithmic features are covered by each result.

### 5.1 Petit-Talamon, Lambert, and Korba (2025)

**Paper:** *Variational Inference with Mixtures of Isotropic Gaussians.*

This is the primary paper motivating the project.

Its contributions include:

- A variational framework based on uniform-weight mixtures of isotropic Gaussians.
- Joint optimization of component means and variances.
- IBW and entropic mirror descent variance updates.
- Geometric interpretations and theoretical derivations of the proposed updates.
- Numerical evaluation on synthetic and real-data examples.

The paper also provides a convergence result for the single-Gaussian case under a strongly log-concave target assumption.

**Limitation relevant to this project:** The single-Gaussian result does not establish a finite-horizon stochastic guarantee for a general mixture with multiple jointly updated component means and variances. The authors identify further optimization guarantees for variable covariance settings as future work.

### 5.2 Huix et al. (2024)

**Paper:** *Theoretical Guarantees for Variational Inference with Fixed-Variance Mixture of Gaussians.*

This work studies Gaussian mixtures with constant mixture weights and fixed covariance matrices.

Because the covariance is fixed, the optimization problem focuses on the locations of the mixture components. The authors formulate the problem through a mollified relative entropy and analyze the resulting interacting-particle gradient descent procedure.

Their theoretical results include:

- A descent result showing that the objective decreases under specified assumptions and step-size conditions.
- An approximation-error bound relating the finite Gaussian mixture to the target distribution in the setting studied by the paper.

**Limitation relevant to this project:** The component variances are fixed rather than jointly optimized. Consequently, these results do not directly establish stability or convergence guarantees for the variable-variance IBW and MD updates.

### 5.3 Comparison of the existing results

| Work | Variance treatment | Main theoretical contribution | Main limitation for Q16 |
|---|---|---|---|
| Petit-Talamon et al. (2025) | Variable isotropic variances | Geometric update derivations; single-Gaussian convergence result under strong log-concavity | No general finite-horizon stochastic guarantee for jointly updated mixtures |
| Huix et al. (2024) | Fixed covariance | Descent result and approximation-error analysis | Does not optimize component variances |

### 5.4 What remains unresolved?

The existing results do not fully address the combination of features in the present project:

- Multiple Gaussian-mixture components.
- Component-specific, variable isotropic variances.
- Joint mean and variance updates.
- Monte Carlo gradient estimates.
- Finite-horizon stability of the raw stochastic iterates.
- A high-probability bound on average joint stationarity.

The central theoretical gap is therefore not simply whether the objective can decrease under idealized or restricted conditions. It is whether the actual stochastic joint-update procedure can be controlled over a finite run, including the behavior of both its means and variances.

---

## 6. Research Gap and Significance

The original paper demonstrates that isotropic Gaussian mixtures can provide a useful balance between approximation flexibility and computational efficiency. It also introduces geometry-informed variance updates that are designed to respect the structure of the variance parameters.

Nevertheless, the general stochastic optimization behavior of these algorithms remains insufficiently understood.

The gap can be summarized as follows:

| Established in related work | Still requiring investigation |
|---|---|
| Efficient isotropic Gaussian-mixture parameterization | Stability of all component means and variances under stochastic joint updates |
| Geometric derivation of IBW and MD updates | Finite-horizon high-probability bounds for the raw stochastic recursions |
| Single-Gaussian convergence under restrictive assumptions | Generalization to multiple interacting mixture components |
| Descent results for fixed-variance mixtures under assumptions | Optimization guarantees when component variances are jointly optimized |

Addressing this gap would improve our understanding of when geometry-informed stochastic variational inference algorithms can be expected to behave reliably.

In particular, theoretical stability results would help clarify whether the empirical advantages of isotropic Gaussian-mixture variational inference are supported by guarantees beyond the special cases already covered in the literature.

---
## 7. Theoretical Analysis (Route A)

We investigate stability and approximate first-order stationarity for the joint mean–variance updates of IBW and MD. We first establish guarantees for exact gradients, then examine the obstacles to extending them to Monte Carlo updates.

### 7.1 Assumptions and Stationarity Residual

Following Sections 2–4, write $\phi=(m_1,\ldots,m_N,\epsilon_1,\ldots,\epsilon_N)$ and $\Phi=(\mathbb R^d)^N\times(0,\infty)^N$. Recall the objective

$$
\begin{aligned}
F(\phi)&=D_{\mathrm{KL}}(q_\phi\Vert\pi)\\
&=\mathbb E_{q_\phi}[V(X)]-H(q_\phi)+\log Z_V.
\end{aligned}
$$

where $H(q)=-\int q(x)\log q(x)\,dx$ and $Z_V=\int e^{-V(x)}\,dx$.

**Assumptions on the target potential**

We assume $V\in C^2(\mathbb R^d)$ and that there exist constants $L>0$, $a_V>0$, and $b_V\geq0$ such that

$$
\begin{aligned}
\lVert \nabla^2 V(x)\rVert _{\mathrm{op}}&\leq L,\\
V(x)&\geq \frac{a_V}{2}\lVert x\rVert ^2-b_V,
\qquad x\in\mathbb R^d.
\end{aligned}
$$

The subscripts on $a_V,b_V$ distinguish the potential constants from the variance bounds in Section 4.2. These assumptions do not require convexity of $V$. The quadratic lower bound ensures $Z_V<\infty$.

Define the normalized gradients

$$
g_j(\phi)=N\nabla_{m_j}F(\phi),\qquad
h_j(\phi)=\frac{2N}{d}\frac{\partial F(\phi)}{\partial \epsilon_j}.
$$

We measure joint stationarity by

$$
\mathcal R(\phi)=\frac1N\sum_{j=1}^N\lVert g_j(\phi)\rVert ^2
+\frac d{2N}\sum_{j=1}^N \epsilon_j h_j(\phi)^2.
$$

Since every $\epsilon_j>0$, $\mathcal R(\phi)=0$ if and only if $\nabla F(\phi)=0$. On any region with $0<\underline{\epsilon}\leq\epsilon_j\leq\overline{\epsilon}<\infty$, the residual controls the squared Euclidean gradient norm used in Section 4.2:

$$
\mathcal{R}(\phi)\geq \kappa\lVert\nabla F(\phi)\rVert^2,
\qquad \kappa=\min\left(N,\frac{2N\underline{\epsilon}}{d}\right)>0.
$$

Thus the residual is equivalent to that squared norm up to positive constants on such a region. Its weighting arises naturally from the descent analysis below.

Our deterministic goals are uniform stability and approximate stationarity for a prescribed residual tolerance $\delta_{\mathcal R}>0$:

$$
\lVert m_{j,t}\rVert \leq M,\qquad 0<\underline{\epsilon}\leq \epsilon_{j,t}\leq\overline{\epsilon}<\infty,
$$

$$
\frac1T\sum_{t=0}^{T-1}\mathcal R(\phi_t)\leq\delta_{\mathcal R}.
$$

The bounds $\underline{\epsilon}$ and $\overline{\epsilon}$ correspond to the variance bounds $a$ and $b$ in Section 4.2. The second condition guarantees a residual at most $\delta_{\mathcal R}$ for at least one iterate, rather than global optimality. To recover the average squared-gradient accuracy $\delta$ in Section 4.2, one may choose $\delta_{\mathcal R}=\kappa\delta$ using the variance lower bound on the relevant compact region.

### 7.2 Compactness of KL Sublevel Sets

**Lemma (KL lower bound)**

Under the assumptions above, there is a constant $C$ independent of $\phi$ such that

$$
F(\phi)\geq\frac{a_V}{2N}\sum_{j=1}^N\lVert m_j\rVert ^2
+\frac d{2N}\sum_{j=1}^N(a_V\epsilon_j-\log \epsilon_j)+C.
$$

The terms $\lVert m_j\rVert ^2$, $a_V\epsilon_j$, and $-\log \epsilon_j$ respectively control mean divergence, variance growth, and variance collapse within a bounded KL sublevel set.

**Proof of the KL lower bound**

The quadratic lower bound on $V$ and the second moment of a Gaussian imply

$$
\mathbb E_{q_\phi}[V(X)]\geq\frac{a_V}{2N}\sum_{j=1}^N(\lVert m_j\rVert ^2+d\epsilon_j)-b_V.
$$

Write $q_j(x)=\mathcal N(x;m_j,\epsilon_j I_d)$. Since $q_\phi(x)\geq q_j(x)/N$, we have $\log q_\phi(x)\geq\log q_j(x)-\log N$. Hence

$$
\begin{aligned}
H(q_\phi)&=-\frac1N\sum_j\int q_j(x)\log q_\phi(x)\,dx\\
&\leq\frac1N\sum_j H(q_j)+\log N\\
&=\frac d{2N}\sum_j\log \epsilon_j+\frac d2\log(2\pi e)+\log N.
\end{aligned}
$$

Substituting the energy and entropy bounds into the KL decomposition proves the lemma with

$$
C=\log Z_V-b_V-\log N-\frac d2\log(2\pi e).
$$

**Proposition (Compactness)**

For every finite $c$, the KL sublevel set

$$
\mathcal S_c=\lbrace \phi\in\Phi:F(\phi)\leq c\rbrace 
$$

is compact, with uniformly bounded means and variances bounded away from zero and infinity.

**Proof of compactness**

Let $\psi(\epsilon)=a_V\epsilon-\log \epsilon$. Then $\psi(\epsilon)\to+\infty$ both as $\epsilon\to0^+$ and as $\epsilon\to\infty$, and its minimum is $\psi_{\min}=1+\log a_V$. For $\phi\in\mathcal S_c$, the lemma gives

$$
\begin{aligned}
&\frac{a_V}{2N}\sum_j\lVert m_j\rVert ^2
+\frac d{2N}\sum_j(\psi(\epsilon_j)-\psi_{\min})\\
&\qquad\leq c-C-\frac d2\psi_{\min}.
\end{aligned}
$$

Every term on the left is nonnegative. Consequently, each mean is bounded and each variance lies in a compact interval $[\underline{\epsilon},\overline{\epsilon}]\subset(0,\infty)$. Thus $\mathcal S_c$ lies inside a compact parameter box

$$
\mathcal K=\overline B_M(0)^N\times[\underline{\epsilon},\overline{\epsilon}]^N\subset\Phi.
$$

On this box the mixture density is continuous in the parameters and has a uniform Gaussian upper envelope. Both $\lvert \log q_\phi(x)\rvert $ and $\lvert V(x)\rvert $ are bounded by a constant times $1+\lVert x\rVert ^2$ (the latter by bounded Hessian). Dominated convergence implies continuity of $F$ on $\mathcal K$. Therefore $\mathcal S_c$ is a closed subset of a compact set, and hence compact.

Compactness alone does not establish trajectory stability. We must also show that the updates remain in the initial sublevel set.

### 7.3 Coordinate Transformations for IBW and MD

For exact gradients, write $g_{j,t}=g_j(\phi_t)$ and $h_{j,t}=h_j(\phi_t)$. Both methods use $m_{j,t+1}=m_{j,t}-\gamma g_{j,t}$, together with the variance updates reviewed in Section 3.5.

**Isotropic Bures–Wasserstein (IBW)**

With $s_j=\sqrt{\epsilon_j}$ and $\widetilde F_{\mathrm{IBW}}(m,s)=F(m,s^2)$ (componentwise square), the variance update gives

$$
s_{j,t+1}=s_{j,t}\lvert 1-\gamma h_{j,t}\rvert .
$$

When $1-\gamma h_{j,t}>0$, this becomes

$$
s_{j,t+1}=s_{j,t}-\gamma s_{j,t}h_{j,t}.
$$

The chain rule yields

$$
\frac{\partial\widetilde F_{\mathrm{IBW}}}{\partial s_j}
=2s_j\frac{\partial F}{\partial \epsilon_j}=\frac dN s_j h_j.
$$

Thus, on the positive branch, IBW is a scaled gradient step with variance-coordinate scaling $N/d$ and mean scaling $N$.

**Entropic Mirror Descent (MD)**

With $u_j=\log \epsilon_j$ and $\widetilde F_{\mathrm{MD}}(m,u)=F(m,e^u)$ (componentwise exponential),

$$
\begin{aligned}
u_{j,t+1}&=u_{j,t}-\gamma h_{j,t},\\
\frac{\partial\widetilde F_{\mathrm{MD}}}{\partial u_j}
&=\epsilon_j\frac{\partial F}{\partial \epsilon_j}=\frac d{2N}\epsilon_j h_j.
\end{aligned}
$$

MD therefore uses the state-dependent variance-coordinate scaling $2N/(d\epsilon_j)$, which is uniformly bounded above and away from zero on compact KL sublevel sets. Its mean scaling is also $N$.

### 7.4 Deterministic Descent and Stationarity

Let $c_0=F(\phi_0)$. For both algorithms, under a sufficiently small fixed step size, we obtain the common descent inequality

$$
\boxed{F(\phi_{t+1})\leq F(\phi_t)-\frac\gamma2\mathcal R(\phi_t).}
$$

**Derivation of the deterministic descent inequality**

**Local smoothness and step size**

On compact parameter regions with positive variance bounds, the first two parameter derivatives of the Gaussian mixture density are bounded by polynomial multiples of the mixture density. The Gaussian envelope and the quadratic bound on $\lvert \log q_\phi\rvert +\lvert V\rvert $ dominate the derivative integrands, including the Hessian term $(\nabla q_\phi)(\nabla q_\phi)^\top/q_\phi$. Differentiation under the integral gives $F\in C^2(\Phi)$. The transformed objectives are therefore twice continuously differentiable.

The transformed image of $\mathcal S_{c_0}$ is compact. Choose a compact convex neighborhood within the transformed domain containing that image in its interior. The transformed gradient is Lipschitz there, with some constant $L_{\mathrm{loc}}>0$. The candidate update directions are uniformly bounded on the transformed sublevel set. A sufficiently small fixed step size thus keeps each candidate update inside the neighborhood, preserving positive square-root coordinates for IBW. This does not require assuming that the next iterate already lies in the initial sublevel set.

**One-step descent**

Suppose $\phi_t\in\mathcal S_{c_0}$. Write $z_t=(m_t,s_t)$ for IBW or $z_t=(m_t,u_t)$ for MD, with $\Delta z_t=z_{t+1}-z_t$. By the descent lemma,

$$
\begin{aligned}
\widetilde F(z_{t+1})\leq{}&\widetilde F(z_t)
+\langle\nabla\widetilde F(z_t),\Delta z_t\rangle\\
&+\frac{L_{\mathrm{loc}}}{2}\lVert \Delta z_t\rVert ^2.
\end{aligned}
$$

The coordinate identities give the first-order contributions

$$
\begin{aligned}
\langle\nabla\widetilde F_{\mathrm{IBW}},\Delta z_t\rangle
&=-\gamma\left(\frac1N\sum_j\lVert g_{j,t}\rVert ^2+\frac dN\sum_j \epsilon_{j,t}h_{j,t}^2\right)\\
&\leq-\gamma\mathcal R(\phi_t),\\
\langle\nabla\widetilde F_{\mathrm{MD}},\Delta z_t\rangle
&=-\gamma\mathcal R(\phi_t).
\end{aligned}
$$

All gradients above are evaluated at $z_t$. For the squared step lengths,

$$
\begin{aligned}
\lVert \Delta z_t^{\mathrm{IBW}}\rVert ^2&=\gamma^2\sum_j(\lVert g_{j,t}\rVert ^2+\epsilon_{j,t}h_{j,t}^2),\\
\lVert \Delta z_t^{\mathrm{MD}}\rVert ^2&=\gamma^2\sum_j(\lVert g_{j,t}\rVert ^2+h_{j,t}^2).
\end{aligned}
$$

Since $\epsilon_{j,t}\geq\underline{\epsilon}>0$ on $\mathcal S_{c_0}$, both expressions are bounded above by $C_{\mathrm{step}}\gamma^2\mathcal R(\phi_t)$ for a finite positive constant $C_{\mathrm{step}}$. Substitution yields

$$
\begin{aligned}
F(\phi_{t+1})\leq{}& F(\phi_t)\\
&-\gamma\left(1-\frac{L_{\mathrm{loc}}C_{\mathrm{step}}\gamma}{2}\right)\mathcal R(\phi_t).
\end{aligned}
$$

Taking $0<\gamma\leq1/(L_{\mathrm{loc}}C_{\mathrm{step}})$, together with the neighborhood condition, establishes the claimed one-step descent. Both restrictions can be satisfied uniformly on the initial sublevel set.

**Stability**

Since $\mathcal R\geq0$, descent implies $F(\phi_{t+1})\leq F(\phi_t)$. Starting at $\phi_0\in\mathcal S_{c_0}$, induction shows that every iterate remains in $\mathcal S_{c_0}$. Compactness therefore guarantees uniform mean and variance bounds.

**Approximate stationarity**

Summing the descent inequality and using $F(\phi_T)\geq0$ gives

$$
\frac\gamma2\sum_{t=0}^{T-1}\mathcal R(\phi_t)\leq F(\phi_0)-F(\phi_T)\leq F(\phi_0).
$$

Consequently,

$$
\boxed{\frac1T\sum_{t=0}^{T-1}\mathcal R(\phi_t)\leq\frac{2F(\phi_0)}{\gamma T}.}
$$

For a sufficiently small fixed step size, this is an $\mathcal O(1/T)$ upper bound. The desired residual tolerance is guaranteed whenever $T\geq 2F(\phi_0)/(\gamma\delta_{\mathcal R})$ (with $T$ a positive integer).

### 7.5 Stochastic Convergence Challenges

For Monte Carlo gradients, write $\widehat g_j=g_j+\xi_j$ and $\widehat h_j=h_j+\zeta_j$. Under conditional unbiasedness, $\mathbb E[\xi_j\mid\phi]=0$ and $\mathbb E[\zeta_j\mid\phi]=0$. For estimators averaging $B$ conditionally independent samples with uniformly bounded second moments on a compact parameter region,

$$
\begin{aligned}
\mathbb E[\lVert \xi_j\rVert ^2\mid\phi]&\leq\frac{C_g}{B},\\
\mathbb E[\lvert \zeta_j\rvert ^2\mid\phi]&\leq\frac{C_h}{B}.
\end{aligned}
$$

Here $C_g$ and $C_h$ are finite constants independent of $B$. Although the mean-squared errors admit $\mathcal O(1/B)$ upper bounds, several obstacles remain:

- **Loss of monotonic descent:** unbiased gradient estimation does not guarantee that the objective decreases at each iteration.
- **Unbounded sampling support:** second-moment bounds alone do not give deterministic bounds on individual estimation errors.
- **Escape from compact regions:** stochastic iterates may leave the region where local smoothness and noise bounds were established.
- **Nonlinear variance updates:** the squared IBW factor and exponential MD factor can amplify sampling errors.

These obstacles prevent a direct extension of the deterministic proof and motivate localization.

### 7.6 Localization Strategy

To accommodate stochastic fluctuations, introduce a larger compact KL sublevel set

$$
\mathcal S_{c_1}=\lbrace \phi\in\Phi:F(\phi)\leq c_1\rbrace ,\qquad c_1>c_0.
$$

Define the first exit time

$$
\tau=\inf\lbrace t\geq0:\phi_t\notin\mathcal S_{c_1}\rbrace ,
$$

with $\inf\emptyset=+\infty$. For $t$ strictly before $\tau$, iterates stay in the compact region, where uniform local bounds are available under the preceding assumptions.

![Conceptual illustration of the localization strategy](localization.jpeg)

*Figure:* The blue and green regions represent the initial and enlarged KL sublevel sets, respectively. The blue trajectory represents exact-gradient updates, the orange trajectory represents stochastic updates, and the red point illustrates the first exit at iteration $\tau$. This is a conceptual illustration, not a simulation result.

The proposed analysis consists of four steps:

1. Establish uniform local smoothness and Monte Carlo noise bounds.
2. Analyze stochastic updates before the first exit.
3. Control the exit probability $\mathbb P(\tau\leq T)$.
4. Combine stability and stationarity into a high-probability guarantee.

For prescribed residual tolerance $\delta_{\mathcal R}>0$ and failure probability $\eta\in(0,1)$, the target is to identify conditions on $\gamma$, $B$, and $T$ such that

$$
\mathbb P\left(\tau>T,\;\frac1T\sum_{t=0}^{T-1}\mathcal R(\phi_t)\leq\delta_{\mathcal R}\right)\geq1-\eta.
$$

This would guarantee both stability and approximate stationarity over the finite horizon. Choosing $\delta_{\mathcal R}=\kappa\delta$ with $\kappa$ computed from the variance lower bound on $\mathcal S_{c_1}$ would also imply the squared-gradient target in Section 4.2. Controlling the exit probability is challenging because second-moment bounds do not guarantee small individual updates. For example, IBW may approach variance collapse when $1-\gamma\widehat h_{j,t}$ approaches zero, while MD's exponential update can produce very large or very small variances.

**The full high-probability guarantee remains unresolved.** It is a research objective, not an established theorem.

### 7.7 Findings and Limitations

**Key Findings**

1. Compact KL sublevel sets provide uniform bounds on the component means and variances.
2. The square-root and logarithmic coordinate transformations allow a common descent analysis for IBW and MD.
3. For exact gradients and a sufficiently small fixed step size, both algorithms are stable and admit an $\mathcal O(1/T)$ upper bound on average stationarity.

**Limitations**

- The analysis requires the stated assumptions on the target potential and a sufficiently small fixed step size. A numerical step-size threshold is not obtained.
- Approximate first-order stationarity does not imply global optimality.
- The full stochastic high-probability guarantee remains unresolved. The relationship between step size, batch size, and iteration horizon requires further study.

Route B examines the variance-update behavior underlying these stability concerns through simplified examples, using $v$ to denote the scalar variance $\epsilon_j$.

---
## 8. Variance Dynamics and Counterexamples (Route B)

This section focuses on analyzing the variance dynamics of the Isotropic Bures-Wasserstein (IBW) and Entropic Mirror Descent (MD) update methods. Using a simplified single-Gaussian model, we investigate how variance stability is affected by different initial variances and step sizes. Numerical examples involving variance collapse, growth, and Monte Carlo sampling are also examined to identify potential instability and limitations of the update methods. 

### 8.1 IBW and MD Variance Update Rules

**Isotropic Bures-Wasserstein (IBW)**

The IBW method updates the variance using the following equation:

$$
v_{k+1,i}=v_{k,i}(1-\gamma\hat{h}_{k,i})^2
$$

where: 
- $v_{k+1,i}$ is the updated variance.
- $v_{k,i}$ is the current variance of the Gaussian component $i$ at iteration $k$.
- $\gamma>0$ is the step size or the learning rate.
- $\hat{h}_{k,i}$ is the Monte Carlo estimate of the variance-update quantity.

IBW multiplies the current variance by a squared adjustment factor; because this factor is squared, the updated variance is always nonnegative. 

However, when $\gamma\hat{h}_{k,i}=1$, then the adjustment factor becomes zero, causing the updated variance to collapse to zero. Although IBW preserves nonnegative variance, it does not guarantee strictly positive variance at every step and for every gradient estimate. 

**Entropic Mirror Descent (MD)**

The MD method updates the variance using an exponential adjustment factor:

$$
v_{k+1,i}=v_{k,i}\exp(-\gamma\hat{h}_{k,i})
$$

Compared to IBW, MD uses an exponential function instead of squaring the adjustment factor. Since the exponential function is always positive for finite inputs, MD preserves strictly positive variance, provided that the initial variance is positive. 

However, MD can still produce extremely small or large variance values. For example, when $\hat{h}_{k,i}<0$, the exponential factor becomes greater than one, causing the variance to increase. 

Even though MD preserves positivity, it does not automatically guarantee that the variance will remain bounded or that the algorithm converges.

**Key Finding:** IBW can reach exactly zero under certain conditions, while MD preserves positive variance for finite updates. However, neither update rule, by itself, guarantees that the variance will remain within a stable range or that the algorithm will converge. 

### 8.2 Single Gaussian Target Analysis

Instead of the full Gaussian-mixture distribution, we consider a simplified single-Gaussian model to better understand the variance-update behavior of IBW and MD, as a single model makes it easier to examine how the variance changes and whether it could collapse to zero or grow too large. 

We assume that the target distribution is:

$$
\pi(x)=N(0,1)
$$

and the approximating distribution is:

$$
q(x)=N(m,v)
$$

where $m$ is the mean and $v>0$ is the variance. The objective is for the approximating distribution to approach the targets: mean, $m\to0$, and variance, $v\to1$.

**Gaussian KL Divergence**

The KL divergence between these two distributions is:

$$
F(m,v)=\frac{1}{2}(m^2+v-1-\ln v)
$$

Differentiating with respect to the variance gives:

$$
\frac{\partial F}{\partial v}=\frac{1}{2}\left(1-\frac{1}{v}\right)
$$

By scaling for $h$, for one Gaussian component in one dimension, we get the exact variance-update quantity of:

$$
h(v)=1-\frac{1}{v}
$$

Then by substituting this exact-gradient quantity into the two variance-update equations, we get:

**IBW:**

$$
v_{k+1}=v_k\left(1-\gamma\left(1-\frac{1}{v_k}\right)\right)^2
$$

**MD:**

$$
v_{k+1}=v_k\exp\left(-\gamma\left(1-\frac{1}{v_k}\right)\right)
$$

**Observed Mathematical Behavior**

IBW and MD behavior for sufficiently small positive step sizes:

- When $v>1$: The exact-gradient quantity $h(v)>0$, so both methods decrease the variance locally toward the target(1).
- When $v=1$: The exact-gradient quantity $h(v)=0$, so both variances remains unchanged.
- When $0<v<1$: The exact-gradient quantity $h(v)<0$, so both methods increase the variance.

**Local Stability Conditions**

We can also examine the stability of the updates around a target variance point such as $v=1$.

The local stability ranges are:

- **IBW:** $0<\gamma<1$
- **MD:** $0<\gamma<2$

These conditions near the target variance indicate whether the simplified exact-gradient updates are locally stable. However, these conditions do not guarantee stability for every initial variance or for the full stochastic Gaussian-mixture algorithm. 

**Key Findings:** Both methods can move the variance toward the target under suitable step sizes, but their stability depends on the update method and the learning rate. 

### 8.3 Variance Collapse Counterexample

To investigate whether variance-update methods can suffer from variance collapse, we consider a single-Gaussian example with the exact gradient.

Assuming the following initial conditions:

- Initial variance: $v_0=3$
- Step size: $\gamma=1.5$

Using the exact-gradient quantity derived in Section 7.2:

$$
h(v)=1-\frac{1}{v}
$$

Substituting the initial variance gives:

$$
h(3)=1-\frac{1}{3}=\frac{2}{3}\approx0.667
$$

**Isotropic Bures-Wasserstein (IBW)**

Substituting the values into the IBW variance-update equation, we get:

$$
v_1^{IBW}=3\left(1-1.5\left(\frac{2}{3}\right)\right)^2
$$

$$
v_1^{IBW}=3(1-1)^2=0
$$

The updated variance becomes exactly zero, demonstrating how IBW can experience variance collapse under certain exact-gradient conditions.

**Entropic Mirror Descent (MD)**

Substituting the same conditions for MD, we get:

$$
v_1^{MD}=3\exp\left(-1.5\left(\frac{2}{3}\right)\right)
$$

$$
v_1^{MD}=3e^{-1}\approx1.1036
$$

Unlike IBW, MD maintains a strictly positive variance because its exponential adjustment factor always remains positive for finite inputs. 

**Key Finding:** This is a counterexample to the claim that IBW always preserves strictly positive variance for arbitrary positive step sizes. But it does not disprove the convergence guarantee that imposes suitable restrictions on the step size or other assumptions. 

### 8.4 Variance Growth

To investigate variance growth, we consider another single-Gaussian example while using the same exact-gradient formula.

Assuming the following initial conditions:

- Initial variance: $v_0=0.5$
- Step size: $\gamma=0.5$

Using the exact-gradient quantity derived in Section 7.2:

$$
h(v)=1-\frac{1}{v}
$$

Substituting the initial variance gives:

$$
h(0.5)=1-\frac{1}{0.5}=1-2=-1
$$

**Isotropic Bures-Wasserstein (IBW)**

Substituting the values into the IBW variance-update equation, we get:

$$
v_1^{IBW}=0.5(1-0.5(-1))^2
$$

$$
v_1^{IBW}=0.5(1.5)^2=1.125
$$

**Entropic Mirror Descent (MD)**

Substituting the same conditions for MD, we get:

$$
v_1^{MD}=0.5\exp(-0.5(-1))
$$

$$
v_1^{MD}=0.5e^{0.5}\approx0.8244
$$

**Observed Behavior**

Both methods increase the variance from its initial value of 0.5:

- IBW increases the variance to 1.125, slightly overshooting the target variance of 1.
- MD increases the variance to approximately 0.8244, moving closer to the target variance but at a slower pace.

Although both methods show an increase in variance, this does not indicate variance explosion, as a single increase does not establish that the variance will continue to grow without bound. 

**Key Finding:** Variance growth can be a normal part of approaching the target distribution when the initial variance is below 1. However, larger updates may overshoot the target variance. 

### 8.5 Unstable Monte Carlo Sampling

To investigate the effects of Monte Carlo sampling on variance stability, we consider a single-Gaussian model with the target distribution $N(0,1)$. 

Unlike the previous examples in 7.3 and 7.4, which used the exact-gradient quantity $h(v)$, a Monte Carlo estimate $\hat{h}(v, Z)$ based on a single sampled value is used.

Assuming the following conditions:

- Initial variance: $v_0=0.5$
- Mean: $m=0$
- Step size: $\gamma=0.2$
- Sample: $Z\sim N(0,1)$, with the observed value $Z=3$

For this simplified model, the sampled variance-update quantity is:

$$
\hat{h}(v,Z)=\left(1-\frac{1}{v}\right)Z^2
$$

Substituting the values gives:

$$
\hat{h}(0.5,3)=\left(1-\frac{1}{0.5}\right)(3)^2
$$

$$
\hat{h}(0.5,3)=(-1)(9)=-9
$$

**Isotropic Bures-Wasserstein (IBW)**

Substituting the sampled estimate into the IBW variance-update equation, we get:

$$
v_1^{IBW}=0.5(1-0.2(-9))^2
$$

$$
v_1^{IBW}=0.5(2.8)^2=3.92
$$

**Entropic Mirror Descent (MD)**

Substituting the same sampled estimate for MD, we get:

$$
v_1^{MD}=0.5\exp(-0.2(-9))
$$

$$
v_1^{MD}=0.5e^{1.8}\approx3.0248
$$

**Observed Behavior**

Both methods produce substantial increases in variance after a single Monte Carlo update:

- IBW increases the variance from 0.5 to 3.92.
- MD increases the variance from 0.5 to approximately 3.0248.

The sampled value $Z=3$ produces a large negative variance-update estimate, causing both methods to overshoot the target variance of 1. 

**Key Finding:** Even when the initial variance is close to the target, Monte Carlo sampling can produce large changes in variance. There is potential instability caused by sampling noise in the example; however, a single large update does not fully prove that the full Gaussian-mixture algorithm will diverge over repeated iterations. 

### 8.6 Findings and Limitations

Our analysis of IBW and MD variance-update methods revealed several findings about variance stability.

**Key Findings:**

1. **Variance Collapse:** IBW can produce a variance of exactly zero under certain step sizes and gradient values. In the example (7.3), an initial value of 3 and a step size of 1.5 caused IBW to collapse to zero, while MD maintained a positive variance of approximately 1.1036.
2. **Variance Growth:** When the initial variance is below the target value of 1, both methods can increase variance. However, an increase in variance does not necessarily indicate instability or explosion. In our example (7.4), IBW slightly overshot the target variance, while MD moved closer to it.
3. **Monte Carlo Sampling Instability:** A large sampled gradient can cause significant variance changes in a simple update. In the example (7.5), a sampled value of $Z=3$ caused both methods to overshoot the target variance (IBW to 3.92 and MD to approximately 3.0248).
4. **Local Stability:** Based on the simplified single-Gaussian exact-gradient model, IBW is locally stable near $v=1$ when $0<\gamma<1$, while MD is locally stable when $0<\gamma<2$.

**Limitations:**

- Even though these examples demonstrate potential problems with variance stability, they are only based on a simplified single-Gaussian model rather than the full Gaussian-mixture algorithm.
- Numerical examples also examine the individual updates, so they do not fully establish whether either method will converge or diverge over repeated iterations.
- Local stability conditions were derived using exact gradients, so they do not automatically apply to the stochastic updates involving Monte Carlo estimation. 

**Overall Section Conclusion**

The analysis of IBW and MD demonstrates that the two methods show different variance-stability properties. While IBW can reach exactly zero under certain conditions, MD preserves positivity for finite updates but may still produce extremely small or large variances. These findings demonstrate why additional assumptions and mathematical analysis are necessary to establish convergence and variance-boundedness guarantees for the full stochastic Gaussian-mixture algorithms. 

---
## 9. Implementation and Numerical Experiments

### 9.1 Experimental Objectives

After examining the variance update rules in Section 7, we implemented IBW and MD in Python to see how they behave when the gradients are estimated by Monte Carlo sampling. We focused on three factors: step size, batch size, and initial variance. We also compared the stationarity residuals of the two methods and tested them on a Gaussian mixture with two components.

### 9.2 Experimental Setup

We started with a standard normal target and a single Gaussian approximation:

$$
\pi(x)=\mathcal{N}(0,1),\qquad q(x)=\mathcal{N}(m,v).
$$

Since the target mean and variance are known, we can directly examine how close the estimated parameters are to their target values. The settings used in the single-Gaussian experiments are listed below.

| Parameter | Value |
|---|---|
| Target mean | 0 |
| Target variance | 1 |
| Initial mean | 2 |
| Initial variance | 0.1, 0.5, 2.0 |
| Step size | 0.01, 0.05, 0.10 |
| Monte Carlo batch size | 4, 16, 64 |
| Number of iterations | 100 |
| Number of runs | 50 |

We used the same random seeds for both methods to make the comparison more consistent. In each experiment, we varied one factor while keeping the other settings fixed.

### 9.3 Effects of Step Size

We first compared the two methods at step sizes of 0.01, 0.05, and 0.10. The initial variance was fixed at 0.5, and the batch size was 16.

![Variance trajectories for different step sizes](step_size.png)

*Figure 1. Median variance trajectories at different step sizes. The shaded areas represent the interquartile ranges across 50 runs.*

At a step size of 0.01, neither method reached the target variance within 100 iterations. The final median variance was approximately 0.935 for IBW and 0.818 for MD. When the step size increased to 0.05 or 0.10, both methods approached 1, but IBW did so faster.

Within the range we tested, increasing the step size helped both methods approach the target variance faster. This does not mean that a larger step size will always work better, as the examples in Section 7 illustrate.

### 9.4 Effects of Batch Size

We then compared batch sizes of 4, 16, and 64, keeping the step size at 0.05 and the initial variance at 0.5. To measure variability across runs, we calculated the interquartile range (IQR) of the variance estimates at each iteration.

![Interquartile range of variance estimates for different batch sizes](batch_size.png)

*Figure 2. Interquartile range of variance estimates across runs.*

For both methods, the variance estimates fluctuated more across runs when the batch size was small. The difference was particularly noticeable in the early iterations.

The following table shows the IQR at iteration 10.

| Batch size | IBW | MD |
|---|---:|---:|
| 4 | 0.1488 | 0.0795 |
| 16 | 0.1018 | 0.0561 |
| 64 | 0.0445 | 0.0295 |

Increasing the batch size reduced the variability for both methods. MD also had a smaller IQR than IBW at iteration 10 for all three batch sizes.

### 9.5 Effects of Initial Variance

Next, we changed the initial variance to 0.1, 0.5, and 2.0 to see how the methods behaved when starting below or above the target variance. The step size was fixed at 0.05, and the batch size was 16.

![Median variance trajectories for different initial variances](initial_variance.png)

*Figure 3. Median variance trajectories from three initial values.*

Both methods approached the target variance of 1 from all three starting values. As shown in Figure 3, IBW generally needed fewer iterations to get close to the target, while MD moved toward it more gradually.

These results suggest that both methods can handle different initial variances under the experimental settings considered here.

### 9.6 Stationarity Analysis

We also examined the joint stationarity residual. For the single-Gaussian model, the residual takes the following form:

$$
\mathcal{R}(m,v)=m^2+\frac{v}{2}\left(1-\frac{1}{v}\right)^2.
$$

We calculated the time-averaged residual for each run:

$$
\overline{\mathcal{R}}_T=
\frac{1}{T}\sum_{k=0}^{T-1}\mathcal{R}(m_k,v_k).
$$

We then took the median across 50 runs. A smaller residual indicates better empirical stationarity performance.

In this experiment, the initial mean was 2, the initial variance was 0.5, the step size was 0.05, and the batch size was 16.

![Median time-averaged stationarity residual](stationarity.png)

*Figure 4. Median time-averaged stationarity residual.*

| Metric | IBW | MD |
|---|---:|---:|
| Initial residual | 4.2500 | 4.2500 |
| Median time-averaged residual after 100 iterations | 0.4226 | 0.4329 |

The time-averaged residual started at 4.2500 and decreased considerably for both methods. After 100 iterations, it reached a median of 0.4226 for IBW and 0.4329 for MD.

The two curves in Figure 4 are almost identical. Although IBW approached the target variance faster in the previous experiments, we did not observe much difference in the stationarity performance of the two methods.

### 9.7 Two-Component Gaussian Mixture Experiments

Finally, we moved from a single Gaussian to a mixture with two components. The target distribution was an equal-weight Gaussian mixture:

$$
\pi(x)=\frac{1}{2}\mathcal{N}(x;-2,1)
+\frac{1}{2}\mathcal{N}(x;2,1).
$$

The target component means were -2 and 2, and both target variances were 1.

The experimental settings are listed below.

| Parameter | Value |
|---|---|
| Target component means | -2, 2 |
| Target component variances | 1, 1 |
| Initial component means | -1, 1 |
| Initial component variances | 0.5, 0.5 |
| Step size | 0.05 |
| Monte Carlo batch size per component | 16 |
| Number of iterations | 100 |
| Number of runs | 50 |

We examined parameter recovery and recorded the minimum and maximum variances observed during the experiments. A run was considered successful if all component means and variances were within 0.05 of their target values after 100 iterations, with the component means matched by their order.

| Metric | IBW | MD |
|---|---:|---:|
| Successful parameter recovery | 50/50 | 50/50 |
| Median maximum parameter error | 0.0105 | 0.0074 |
| Minimum variance | 0.5000 | 0.5000 |
| Maximum variance | 1.1525 | 1.0081 |

Both methods recovered the target parameters in all 50 runs. We did not observe variance collapse or explosion.

However, the maximum variance was higher for IBW than for MD (1.1525 compared with 1.0081). This indicates that IBW produced a larger temporary overshoot in these experiments. MD also had a slightly smaller median maximum parameter error.

### 9.8 Findings and Limitations

In our single-Gaussian experiments, IBW generally approached the target variance faster. MD showed less variability across runs at iteration 10 in the batch-size comparison and less variance overshoot in the two-component experiment. Both methods performed similarly in terms of stationarity and successfully recovered the mixture parameters.

These conclusions are based on the settings we tested. We only considered one-dimensional Gaussian targets with one or two components. The results may differ for higher-dimensional distributions or mixtures with more components.

We cannot conclude that either method is stable for every step size, initial value, or target distribution. In particular, the absence of variance collapse in 50 runs does not rule out rare unstable updates. Further theoretical analysis is needed to establish general stochastic optimization guarantees.

### 9.9 Python Implementation and Reproducibility

We used ChatGPT to help implement the two algorithms in Python and design the experiments.

Before running the simulations, we checked the single-Gaussian updates against hand calculations. For the two-component mixture, we also compared the implemented mixture score with its analytical expression at five points.

We used the same random seeds for IBW and MD so that both methods received the same sequences of standard normal draws in each comparison.

The code and experimental outputs are available in our [Python notebook](https://github.com/jiawenzhao0401-jz1262/q16-gaussian-mixture-vi/blob/main/notebooks/numerical_experiments.ipynb).

---

## 10. Project Organization and Team Contributions

The project is divided into two complementary parts.

### Phase 1: Literature review and research formulation

This phase covers:

- Reviewing the original NeurIPS 2025 paper.
- Explaining the motivation for isotropic Gaussian-mixture variational inference.
- Describing the variational family and joint mean–variance optimization algorithms.
- Summarizing existing theoretical guarantees.
- Identifying the limitations of existing results.
- Formulating the research problem and documenting the research gap.
- Coordinating the structure and presentation of the research document and GitHub project page.

### Phase 2: Theoretical and computational investigation

This phase is being undertaken by other project team members and includes:

- Developing mathematical arguments and proofs.
- Deriving theoretical bounds and optimization guarantees.
- Implementing the relevant algorithms in Python.
- Conducting computational experiments.
- Presenting numerical results and discussing their implications.

The results of Phase 2 will be incorporated into the final project documentation once they are available.


### AI-Assisted Research Process

**Theoretical Analysis (Route A)**

ChatGPT and Gemini were used to assist in the development and verification of the theoretical analysis. ChatGPT helped explore mathematical approaches, including KL lower bounds, compactness of sublevel sets, coordinate transformations, and deterministic descent arguments. Gemini was used as an additional tool to cross-check the derivations and identify potential mathematical inconsistencies.

The intermediate proof steps were also manually reviewed, with particular attention to gradient scaling factors, chain-rule calculations, and the assumptions required for the theoretical guarantees.

During the research process, we found that the deterministic descent argument could not be directly extended to stochastic updates because unbiased gradient estimation alone does not guarantee trajectory stability. Through AI feedback and manual review, the analysis was refined by clarifying the IBW positivity condition, introducing a compact convex neighborhood, and exploring a first-exit-time localization strategy.

Although AI tools helped improve the mathematical reasoning and identify gaps in the analysis, their suggestions were critically evaluated rather than accepted without verification. The full stochastic high-probability guarantee remains an open problem in our analysis.

---

## 11. Planned Research Document Structure

The final research document and project website will follow a consistent structure:

1. **Introduction and Motivation** — background on variational inference and Gaussian mixtures.
2. **Review of the Original Paper** — model, objective, algorithms, experiments, and theoretical contributions.
3. **Problem Formulation** — formal statement of the joint mean–variance optimization problem.
4. **Literature Review** — existing theoretical results and their assumptions.
5. **Research Gap** — what is not yet established and why it matters.
6. **Theoretical Analysis** — proof development and theoretical results.
7. **Computational Experiments** — implementation and numerical evaluation.
8. **Discussion and Conclusion** — interpretation, limitations, and future directions.

Sections 1–5 establish the motivation and theoretical context. Sections 6–8 will be completed and updated as the team's theoretical and computational work progresses.

---

## 12. References

1. Petit-Talamon, M., Lambert, M., & Korba, A. (2025). **Variational Inference with Mixtures of Isotropic Gaussians.** *Advances in Neural Information Processing Systems (NeurIPS 2025).*  
   [arXiv:2506.13613](https://arxiv.org/abs/2506.13613)  
   [NeurIPS paper page](https://papers.nips.cc/paper_files/paper/2025/hash/d551343f85fcf5e1a230fd393406306e-Abstract-Conference.html)

2. Huix, T., Korba, A., Oliviero Durmus, A., & Moulines, E. (2024). **Theoretical Guarantees for Variational Inference with Fixed-Variance Mixture of Gaussians.** *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235, 20700–20721.  
   [PMLR paper page](https://proceedings.mlr.press/v235/huix24a.html)  
   [arXiv:2406.04012](https://arxiv.org/abs/2406.04012)


---

## 13. AI-Assisted Research Workflow

### 1. Problem Exploration & Literature Review
- Used ChatGPT to clarify the research problem, explore mathematical approaches, and identify relevant academic literature.
- Used AI to assist with reviewing and organizing papers, with interpretations cross-checked against original sources.

### 2. Theoretical Analysis & Mathematical Verification
- Used ChatGPT and Gemini to explore theoretical arguments, including KL lower bounds, compactness of sublevel sets, and descent analysis.
- Manually reviewed intermediate derivations, assumptions, gradient scaling factors, and chain-rule calculations.

### 3. GitHub Blog & Technical Documentation
- Used AI to organize research ideas, structure the GitHub project blog, and improve technical documentation.
- Used AI assistance for LaTeX formatting and mathematical expression presentation.

### 4. Python Implementation & Experimental Design
- Used ChatGPT and Codex to implement the IBW and MD algorithms in Python, design numerical experiments, and generate figures.
- Shared simulation outputs with AI for further analysis and refined the experimental design through iterative feedback, including tracking variance changes throughout the optimization process.

### 5. Verification & Human Oversight
- Verified single-Gaussian updates through hand calculations and checked the two-component mixture score against its analytical expression.
- Critically evaluated AI-generated suggestions rather than accepting them as established results. Final mathematical interpretations and conclusions remained the responsibility of the research team.

---

## Acknowledgment

This project is part of STAT 588: Data Mining, Fall 2026. The work is conducted collaboratively by the course project team.
