# Methodology — Transformer from Scratch

The goal is to derive every operation from first principles, then verify the implementation against PyTorch's reference modules. The notebooks use a NumPy / sklearn fallback so they run inside Dataiku DSS without GPU; the production model is PyTorch.

> **Production model:** PyTorch `transformer_scratch.models.Transformer`.
> **Notebook stand-in (Dataiku-compatible):** NumPy single-head attention forward + backward, plus a sklearn per-position LogisticRegression baseline.

---

## 1. Notation
- $X \in \mathbb{R}^{n \times d_{\text{model}}}$ — input token embeddings (sequence length $n$).
- $W^Q, W^K, W^V \in \mathbb{R}^{d_{\text{model}} \times d_k}$ — learned projection matrices.
- $Q = X W^Q$, $K = X W^K$, $V = X W^V$.
- $h$ heads; $d_k = d_{\text{model}} / h$.

## 2. Token + positional embedding
A token id $t_i \in \{0, \dots, V-1\}$ is mapped to an embedding $e_i = E[t_i] \in \mathbb{R}^{d_{\text{model}}}$ where $E \in \mathbb{R}^{V \times d_{\text{model}}}$. The Transformer has no recurrence, so we add a **positional encoding** $P \in \mathbb{R}^{n \times d_{\text{model}}}$ defined by

$$
P_{i, 2k}   = \sin\!\left(i \cdot 10000^{-2k / d_{\text{model}}}\right), \qquad
P_{i, 2k+1} = \cos\!\left(i \cdot 10000^{-2k / d_{\text{model}}}\right).
$$

**Why sinusoids?** For any fixed offset $\Delta$, $P_{i+\Delta}$ is a linear function of $P_i$ via the angle-addition formulas — so the model can learn relative-position attention as a single linear layer. Concretely, with $\omega_k = 10000^{-2k/d_{\text{model}}}$,

$$
\begin{aligned}
\sin(\omega_k(i + \Delta)) &= \cos(\omega_k \Delta) \sin(\omega_k i) + \sin(\omega_k \Delta) \cos(\omega_k i),\\
\cos(\omega_k(i + \Delta)) &= \cos(\omega_k \Delta) \cos(\omega_k i) - \sin(\omega_k \Delta) \sin(\omega_k i),
\end{aligned}
$$

so $P_{i+\Delta}$ lies in the span of $P_i$.

The encoder input is $X = E[t] + P$.

## 3. Scaled dot-product attention — forward
For one head:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V.
$$

Step by step:

1. **Scores:** $S = Q K^\top \in \mathbb{R}^{n \times n}$.
2. **Scale:** $\tilde S = S / \sqrt{d_k}$. The $\sqrt{d_k}$ keeps the variance of dot products at 1 when $Q, K$ have unit-variance entries — a vanilla softmax of variance-$d_k$ inputs would saturate.
3. **Mask** (decoder only): $\tilde S_{ij} \leftarrow -\infty$ for $j > i$ to enforce causality.
4. **Softmax:** $A_{ij} = \exp(\tilde S_{ij}) / \sum_{j'} \exp(\tilde S_{ij'})$.
5. **Mix:** $O = A V \in \mathbb{R}^{n \times d_v}$.

## 4. Scaled dot-product attention — backward (single head, derived by hand)
Let $L$ be the loss and $\mathrm{d}O$ the upstream gradient. Standard matrix calculus gives:

1. $\mathrm{d}V = A^\top \mathrm{d}O$.
2. $\mathrm{d}A = \mathrm{d}O\, V^\top$.
3. **Softmax Jacobian.** For a single row $a = \operatorname{softmax}(s)$, $\partial a_i / \partial s_j = a_i (\delta_{ij} - a_j)$. Stacked into a row-wise rule:
   $$
   \mathrm{d}\tilde S_{ij} = A_{ij}\,\bigl(\mathrm{d}A_{ij} - \textstyle\sum_{j'} \mathrm{d}A_{ij'} A_{ij'}\bigr).
   $$
4. $\mathrm{d}S = \mathrm{d}\tilde S / \sqrt{d_k}$.
5. $\mathrm{d}Q = \mathrm{d}S\, K$ and $\mathrm{d}K = \mathrm{d}S^\top Q$.
6. Project back: $\mathrm{d}W^Q = X^\top \mathrm{d}Q$, etc., and $\mathrm{d}X = \mathrm{d}Q (W^Q)^\top + \mathrm{d}K (W^K)^\top + \mathrm{d}V (W^V)^\top$.

The notebook validates these against a central-difference estimate $\bigl(L(W + \epsilon) - L(W - \epsilon)\bigr) / (2\epsilon)$ at $\epsilon = 10^{-4}$ — relative error must be below $10^{-5}$.

## 5. Multi-head attention
Concatenate $h$ independent heads and project:

$$
\operatorname{MHA}(X) = \bigl[\operatorname{head}_1, \dots, \operatorname{head}_h\bigr] W^O,
\qquad \operatorname{head}_i = \operatorname{Attention}(X W^Q_i, X W^K_i, X W^V_i).
$$

In implementation, all heads share one linear layer of width $d_{\text{model}}$ that we **reshape** to $(n, h, d_k)$ — equivalent to per-head matrices but cache-friendly.

## 6. Position-wise feed-forward
$$
\operatorname{FFN}(x) = \operatorname{ReLU}(x W_1 + b_1) W_2 + b_2,
$$
with $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$. We use $d_{\text{ff}} = 4 d_{\text{model}}$ as in the paper.

## 7. Residual + LayerNorm
Each sub-layer wraps as $y = \operatorname{LayerNorm}(x + \operatorname{Sublayer}(x))$. LayerNorm of a vector $z \in \mathbb{R}^d$ is
$$
\mu = \tfrac1d \sum_i z_i,\qquad \sigma^2 = \tfrac1d \sum_i (z_i - \mu)^2,\qquad \operatorname{LN}(z) = \gamma \odot \frac{z - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta.
$$
LayerNorm normalises **per-token** (across the feature axis), not per-batch — making the model insensitive to batch size at inference time.

## 8. Decoder
Two attention sub-layers per decoder block:
- **Masked self-attention** over the partial decoder output (causal mask).
- **Cross-attention** with $Q$ from the decoder, $K, V$ from the encoder output.

Followed by a position-wise FFN and a final linear $\to$ vocab projection.

## 9. Training objective
Cross-entropy over output positions with $\langle$pad$\rangle$ ignored:
$$
L = - \frac{1}{|\mathcal{P}|} \sum_{(i,t) \in \mathcal{P}} \log p_\theta(t \mid \text{prefix}),
$$
where $\mathcal{P}$ is the set of non-pad positions. Optimiser: Adam with the warmup schedule from the paper,
$$
\eta_t = d_{\text{model}}^{-1/2} \min(t^{-1/2},\ t \cdot t_{\text{warmup}}^{-3/2}).
$$

## 10. Cross-validation
The synthetic data generator partitions sequence lengths into a **train range (4-16)** and an **eval range (17-32)** so the held-out test set is a length-extrapolation probe.

## 11. Evaluation metrics
| Quantity | Definition |
|----------|------------|
| Token accuracy | exact-match per output token (ignores pad) |
| Sequence accuracy | all tokens in a sequence correct |
| Mean attention entropy per head | $-\sum_j A_{ij}\log A_{ij}$, averaged over $i$ and over a held-out batch — low entropy = sharp focus |

## 12. Notebook fallback (Dataiku-compatible)
- Notebook 03 derives single-head attention forward + backward in pure NumPy and validates the gradient.
- Notebook 04 computes per-position token accuracy with a sklearn `LogisticRegression` baseline that takes the encoder's pre-attention positional features and predicts the next-token id directly.
- This avoids any `torch` import in notebooks while preserving the math story.

## 13. References
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
- Ba, Kiros, Hinton, *Layer Normalization*, 2016.
- Kingma & Ba, *Adam*, 2014.
