# ML from first principles

A math-first study of machine learning: every topic is **derived on paper**, **implemented from scratch** in NumPy, and paired with a **discussion of a primary paper** and a curated list of videos, articles, blogs and papers.

## How each topic works

1. Watch one lecture for intuition.
2. Derive every result on paper (`notes.md`).
3. Implement it from scratch and check it against a library (`from_scratch.ipynb`).
4. Read one primary source and write a discussion (`paper-discussion.md`).
5. Collect the best resources (`resources.md`).

## Roadmap

The order follows Stanford CS229 and Bishop's *Pattern Recognition and Machine Learning*. ✅ = done, 🔄 = in progress.

| # | Topic | Derive | Primary source | Status |
|---|---|---|---|---|
| 0 | [Math check](00-math-check/) | Linear algebra, matrix calculus, MLE/MAP, optimization | MML book | 🔄 |
| **Phase 1: Linear models** |||||
| 1 | [Linear regression](01-linear-regression/) | Normal equations 3 ways, Gauss–Markov, GD convergence | Legendre (1805), Gauss (1809) | 🔄 |
| 2 | Bias–variance and regularization | Bias–variance decomposition, ridge, lasso as MAP | Hoerl & Kennard (1970), Tibshirani (1996) | |
| 3 | Bayesian linear regression | Posterior, predictive distribution, evidence | MacKay (1992) | |
| 4 | Logistic regression | Cross-entropy from Bernoulli MLE, Newton/IRLS, softmax | Cox (1958) | |
| 5 | Exponential family and GLMs | Log-partition derivatives, link functions | Nelder & Wedderburn (1972) | |
| 6 | Generative classifiers | GDA, naive Bayes, Laplace smoothing | Ng & Jordan (2001) | |
| **Phase 2: Margins and kernels** |||||
| 7 | Support vector machines | Lagrangian dual, KKT, hinge loss | Cortes & Vapnik (1995) | |
| 8 | Kernel methods | Kernel trick, Mercer, representer theorem | Schölkopf & Smola | |
| 9 | Gaussian processes | GP posterior, marginal likelihood | Rasmussen & Williams (2006) | |
| **Phase 3: Learning theory** |||||
| 10 | Generalization | Hoeffding + union bound, VC dimension | Valiant (1984) | |
| **Phase 4: Trees and ensembles** |||||
| 11 | Decision trees | Entropy, information gain, Gini | Breiman et al. (1984) | |
| 12 | Bagging and random forests | Variance of correlated averages | Breiman (1996, 2001) | |
| 13 | Boosting | AdaBoost as exp-loss stagewise fit, gradient boosting, XGBoost gain | Freund & Schapire (1997), Friedman (2001), Chen & Guestrin (2016) | |
| **Phase 5: Unsupervised and latent variables** |||||
| 14 | k-means and Gaussian mixtures | Coordinate descent, responsibilities | Lloyd (1982) | |
| 15 | Expectation–maximization | Jensen, ELBO, monotone likelihood | Dempster, Laird & Rubin (1977) | |
| 16 | PCA, PPCA, ICA | Max variance = min reconstruction, SVD link | Pearson (1901), Tipping & Bishop (1999) | |
| 17 | Variational inference | KL, mean-field, reparameterization | Blei et al. (2017) | |
| **Phase 6: Deep learning** |||||
| 18 | Neural networks and backprop | Reverse-mode chain rule, init variance | Rumelhart, Hinton & Williams (1986) | |
| 19 | Optimization for deep nets | Momentum, Adam bias correction, batch norm | Kingma & Ba (2014) | |
| 20 | CNNs and ResNets | Convolution as linear map, residual gradients | LeCun et al. (1998), He et al. (2015) | |
| 21 | Sequence models and attention | BPTT, LSTM gates, scaled dot-product attention | Hochreiter & Schmidhuber (1997), Vaswani et al. (2017) | |
| 22 | Deep generative models | VAE ELBO, GAN minimax, diffusion loss | Kingma & Welling (2013), Goodfellow et al. (2014), Ho et al. (2020) | |

Optional Phase 7: reinforcement learning (MDPs, Bellman equations, policy gradients).

## Core references

- Deisenroth, Faisal, Ong — [Mathematics for Machine Learning](https://github.com/mml-book/mml-book.github.io) (free)
- Bishop — [Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/people/cmbishop/prmlbook/) (free)
- Murphy — [Probabilistic Machine Learning 1 & 2](https://github.com/probml/pml-book) (free)
- James et al. — [ISLP](https://statlearning.com) and Hastie, Tibshirani, Friedman — *The Elements of Statistical Learning* (free)
- Goodfellow, Bengio, Courville — *Deep Learning*; Bishop & Bishop — *Deep Learning: Foundations and Concepts* (2024)
- [Stanford CS229 notes](https://cs229.stanford.edu/main_notes.pdf) and [Cornell CS4780 lectures](https://www.cs.cornell.edu/courses/cs4780/2018fa/lectures)

## Repo layout

```
NN-topic-name/
  notes.md              derivations (LaTeX in Markdown, renders on GitHub)
  from_scratch.ipynb    NumPy implementation + library check
  paper-discussion.md   primary source summary and critique
  resources.md          videos, articles, blogs, papers
```
