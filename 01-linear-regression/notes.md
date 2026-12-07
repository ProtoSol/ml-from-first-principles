# 1. Linear regression from first principles

One model, three derivations that all land on the same answer:

$$\hat\theta = (X^\top X)^{-1}X^\top y$$

Calculus, geometry and probability each explain a different part of why it works.

## Setup and notation

$n$ examples, $d$ features (including a column of ones for the intercept). Design matrix $X \in \mathbb{R}^{n\times d}$, targets $y\in\mathbb{R}^n$, weights $\theta\in\mathbb{R}^d$, predictions $\hat y = X\theta$.

Least-squares objective:

$$J(\theta) = \frac{1}{2}\sum_{i=1}^{n}\left(x_i^\top\theta - y_i\right)^2 = \frac{1}{2}\lVert X\theta - y\rVert_2^2$$

The $\tfrac12$ only tidies the gradient. Two matrix-calculus facts are all we need:

$$\nabla_\theta\,(b^\top\theta) = b, \qquad \nabla_\theta\,(\theta^\top A\theta) = (A + A^\top)\theta = 2A\theta \text{ if } A \text{ is symmetric}$$

## Derivation 1: calculus gives the normal equations

**Expand.** The cross terms $\theta^\top X^\top y$ and $y^\top X\theta$ are equal scalars:

$$J(\theta) = \tfrac{1}{2}\left(\theta^\top X^\top X\theta - 2y^\top X\theta + y^\top y\right)$$

**Differentiate** ($X^\top X$ is symmetric):

$$\nabla_\theta J(\theta) = X^\top X\theta - X^\top y$$

**Set to zero** — the normal equations:

$$X^\top X\hat\theta = X^\top y \quad\Longrightarrow\quad \hat\theta = (X^\top X)^{-1}X^\top y$$

**Check it is a minimum.** The Hessian is $X^\top X$, and $v^\top X^\top X v = \lVert Xv\rVert^2 \ge 0$, so $J$ is convex. With full column rank, $Xv = 0 \Rightarrow v = 0$, so $X^\top X \succ 0$: $J$ is strictly convex, the inverse exists and $\hat\theta$ is the unique global minimum.

**Single-feature sanity check:**

$$\hat\theta_1 = \frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sum_i (x_i-\bar x)^2} = \frac{\operatorname{Cov}(x,y)}{\operatorname{Var}(x)}, \qquad \hat\theta_0 = \bar y - \hat\theta_1\bar x$$

## Derivation 2: geometry, no calculus

Every prediction $X\theta$ lies in the column space $C(X)$. Least squares finds the point of $C(X)$ closest to $y$: the orthogonal projection. At that point the residual $e = y - X\hat\theta$ is orthogonal to every column of $X$:

$$X^\top(y - X\hat\theta) = 0 \quad\Longrightarrow\quad X^\top X\hat\theta = X^\top y$$

Same normal equations, from Pythagoras: for any $\theta$, $\lVert y - X\theta\rVert^2 = \lVert e\rVert^2 + \lVert X(\hat\theta-\theta)\rVert^2 \ge \lVert e\rVert^2$.

**The hat matrix.**

$$\hat y = \underbrace{X(X^\top X)^{-1}X^\top}_{H}\,y, \qquad H^\top = H,\quad H^2 = H,\quad \operatorname{tr}(H) = d$$

$H$ is symmetric and idempotent, which defines an orthogonal projection. $I - H$ projects onto the residual space, and $\operatorname{tr}(I-H) = n-d$ is where the residual degrees of freedom come from.

**Numerics.** Never form $(X^\top X)^{-1}$ in code: it squares the condition number. Use QR ($X = QR \Rightarrow R\hat\theta = Q^\top y$) or the SVD, as `np.linalg.lstsq` does.

## Derivation 3: Gaussian MLE explains why *squared* error

**Model.**

$$y_i = x_i^\top\theta + \varepsilon_i,\quad \varepsilon_i \overset{\text{iid}}{\sim}\mathcal N(0,\sigma^2) \iff y_i\mid x_i \sim \mathcal N(x_i^\top\theta, \sigma^2)$$

**Log-likelihood.**

$$\ell(\theta,\sigma^2) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\lVert y - X\theta\rVert^2$$

**Over $\theta$:** the first term has no $\theta$, so maximizing $\ell$ = minimizing $\lVert y - X\theta\rVert^2$. The MLE *is* least squares.

**Over $\sigma^2$:**

$$\frac{\partial\ell}{\partial\sigma^2} = -\frac{n}{2\sigma^2} + \frac{\lVert y - X\hat\theta\rVert^2}{2\sigma^4} = 0 \quad\Longrightarrow\quad \hat\sigma^2_{\text{MLE}} = \frac{1}{n}\lVert y - X\hat\theta\rVert^2$$

**The MLE of $\sigma^2$ is biased.** $e = (I-H)\varepsilon$, and with the trace trick $\mathbb E[\varepsilon^\top A\varepsilon] = \sigma^2\operatorname{tr}(A)$:

$$\mathbb E\lVert e\rVert^2 = \sigma^2\operatorname{tr}(I-H) = \sigma^2(n-d) \quad\Longrightarrow\quad s^2 = \frac{\lVert e\rVert^2}{n-d} \text{ is unbiased}$$

**Link forward.** Laplace noise gives least absolute deviations; a Gaussian prior on $\theta$ makes the MAP estimate ridge regression (Topic 2).

## Properties and the Gauss–Markov theorem

**Unbiased:**

$$\hat\theta = (X^\top X)^{-1}X^\top(X\theta+\varepsilon) = \theta + (X^\top X)^{-1}X^\top\varepsilon \quad\Longrightarrow\quad \mathbb E[\hat\theta] = \theta$$

**Covariance** (with $A = (X^\top X)^{-1}X^\top$, $\operatorname{Cov}(\varepsilon) = \sigma^2 I$):

$$\operatorname{Cov}(\hat\theta) = \sigma^2 AA^\top = \sigma^2(X^\top X)^{-1}$$

Near-collinear features make $X^\top X$ nearly singular and these variances explode (multicollinearity), which motivates ridge.

**Gauss–Markov.** If $\mathbb E[\varepsilon]=0$ and $\operatorname{Cov}(\varepsilon)=\sigma^2 I$ (no normality needed), OLS is the Best Linear Unbiased Estimator.

*Proof.* Take any linear $\tilde\theta = Cy$ and write $C = A + D$.

1. Unbiased for every $\theta$ requires $CX = I$. Since $AX = I$, this forces $DX = 0$.
2. $\operatorname{Cov}(\tilde\theta) = \sigma^2 CC^\top = \sigma^2(AA^\top + AD^\top + DA^\top + DD^\top)$.
3. $AD^\top = (X^\top X)^{-1}(DX)^\top = 0$, and $DA^\top$ is its transpose.
4. Hence

$$\operatorname{Cov}(\tilde\theta) = \sigma^2(X^\top X)^{-1} + \sigma^2 DD^\top \succeq \operatorname{Cov}(\hat\theta)$$

with equality only when $D = 0$. $\blacksquare$

"Best" is only among *unbiased* estimators. Ridge and lasso trade a little bias for a big drop in variance — Topic 2.

## Gradient descent

**Batch:**

$$\theta^{(t+1)} = \theta^{(t)} - \alpha X^\top\left(X\theta^{(t)} - y\right)$$

**Stochastic (LMS rule):**

$$\theta \leftarrow \theta + \alpha\left(y_i - x_i^\top\theta\right)x_i$$

**Convergence.** With $\delta_t = \theta^{(t)} - \hat\theta$ and $X^\top X\hat\theta = X^\top y$:

$$\delta_{t+1} = (I - \alpha X^\top X)\,\delta_t \quad\Longrightarrow\quad \delta_t = (I - \alpha X^\top X)^t\,\delta_0$$

In the eigenbasis each component shrinks by $|1-\alpha\lambda_j|$ per step, so GD converges iff $0 < \alpha < 2/\lambda_{\max}$. With the best step the slowest direction contracts by $(\kappa-1)/(\kappa+1)$, $\kappa = \lambda_{\max}/\lambda_{\min}$. Standardize features to shrink $\kappa$.

| Method | Cost | Use when |
|---|---|---|
| Normal equations via QR / SVD | $O(nd^2)$ once | $d$ up to a few thousand, data fits in memory |
| Batch GD | $O(nd)$ per step | large $d$, or as a stepping stone to models with no closed form |
| SGD / mini-batch | $O(d)$ or $O(bd)$ per step | huge $n$ or streaming data |

## Assumptions and what breaks

| Assumption | Needed for | If it fails | Fix |
|---|---|---|---|
| Linear in parameters | Everything | Biased fit, patterned residuals | Feature maps, later kernels |
| Full column rank | Unique $\hat\theta$ | Infinitely many solutions (always when $d > n$) | Pseudo-inverse, ridge |
| $\mathbb E[\varepsilon\mid X] = 0$ | Unbiasedness | Biased $\hat\theta$ (omitted variables) | Better features, instrumental variables |
| Equal noise variance | Gauss–Markov, standard errors | Not "best", wrong SEs | Weighted LS, robust SEs |
| Uncorrelated noise | Gauss–Markov, standard errors | Same (common in time series) | Generalized LS |
| Gaussian noise | MLE link, exact t/F tests | Outliers dominate | Huber or absolute loss |

## Exercises

- [ ] Derive the single-feature slope and intercept from the $2\times 2$ normal equations.
- [ ] Prove $H$ is symmetric, idempotent, with trace $d$. Show residuals sum to zero when $X$ has an intercept.
- [ ] With the thin SVD $X = U\Sigma V^\top$, show $\hat\theta = V\Sigma^{-1}U^\top y$. What happens when a singular value is tiny?
- [ ] Derive weighted least squares: $\hat\theta = (X^\top WX)^{-1}X^\top Wy$. Which noise model makes it the MLE?
- [ ] Show $R^2 = 1 - \lVert e\rVert^2/\lVert y-\bar y\rVert^2$ equals $\operatorname{corr}(y,\hat y)^2$ (with an intercept).
- [ ] Code: OLS three ways (normal equations, `lstsq`, batch GD) vs. scikit-learn; plot GD loss with a step above $2/\lambda_{\max}$. Reference solution: [`from_scratch.ipynb`](from_scratch.ipynb).
- [ ] Code: simulate 1,000 datasets and check $\mathbb E[\hat\theta] = \theta$ and $\operatorname{Cov}(\hat\theta) = \sigma^2(X^\top X)^{-1}$. Reference solution in the notebook.
