# N-gram Memory

The N-gram Embedding in Qwen4-Max turns the hashed rows of the previous problem into an update of the residual stream. Qwen has not released Qwen4-Max weights or a technical report, but its announcement names this layer for the model, and Qwen's architecture paper builds it on the Engram conditional memory of Cheng et al. (2026), whose equations this problem follows. The heart of the problem is the context-aware gate computed separately for every residual branch, followed by a short causal convolution.

## Static memory needs a context check

A hashed lookup returns the same vectors for an n-gram wherever it appears. That is useful for fixed phrases, but the same tokens can mean different things in different contexts, and a collision can hand a position the vector of an unrelated n-gram. A static memory that adds the retrieved vector unconditionally injects that noise every time.

Engram gates the memory with the current hidden state. The memory vector $e_t$ is projected to a key $k_t$ and a value $v_t$, and the gate is the sigmoid of the scaled similarity between the normalized hidden state and the normalized key. When the context agrees with the memory the gate approaches 1, and when they conflict it approaches 0, so the layer can switch a retrieval off without changing the table.

Both sides are normalized before the dot product, so the gate depends only on the directions of the two vectors. Dividing by $\sqrt d$ keeps the score in the range where the sigmoid still responds.

## One gate per residual branch

Qwen4-Max widens the residual stream into parallel branches through Gated Residual. Engram Section 2.4 describes how its memory attaches to such a stream. The embedding table and the value projection $W_V$ are shared by all branches, while each branch $m$ owns a key projection $W_K^{(m)}$ and computes its own gate $\alpha_t^{(m)}$ against its own hidden state.

A single-branch gate would compute one score for the whole stream and force every branch to accept the same amount of memory. Branches carry different content, so the per-branch gate lets one branch take the memory while another ignores it. Because the value is shared, every branch receives the same memory content and the branches differ only in how strongly they admit it.

## Mixing neighbours with a short convolution

After gating, Engram runs a depthwise causal convolution with kernel width 4 and a dilation equal to the largest n-gram order, applies SiLU, and adds the gated memory back as a residual. With dilation $N$ the taps sit $N$ positions apart, so each tap reads a memory computed from a separate stretch of tokens. Each channel has its own kernel, and padding on the left keeps the layer causal.

The exercise follows the Engram demo code for every detail the paper leaves open. Each branch is normalized by its own RMSNorm with epsilon $10^{-5}$ before the convolution, the padding is zeros, the convolution has no bias, SiLU comes after it, and weight index $w-1$ multiplies the current position. The two gate norms use the machine epsilon of the input dtype, which is the default of the RMSNorm module in the demo code. The demo also applies a signed square root to the score before the sigmoid, and the exercise follows the plain sigmoid printed in version 2 of the paper instead.

The final update $H'=H+Y$ adds $Y$ to every branch, so the memory enters the stream at layer two and every later layer can read it.

## A one-branch gating example

Take width $d=2$, one branch and a value $v_t=(2,0)$. At a position where the hidden state is $(1,1)$ and the key is $(3,3)$, both normalize to $(1,1)$, the dot product is 2, and the score is $2/\sqrt2\approx1.414$. The gate is $\sigma(1.414)\approx0.804$, so the gated value is about $(1.609, 0)$.

At a position where the hidden state is $(1,-1)$ and the key is $(-1,1)$, the normalized vectors point in opposite directions and the score is $-1.414$. The gate drops to about $0.196$ and the gated value to about $(0.391, 0)$. The same memory is admitted strongly in the first context and mostly suppressed in the second.

The convolution path then normalizes each gated value again, and both become about $(1.414, 0)$. The residual term $\tilde V$ is what carries the gate's decision through to $Y$.

## Common mistakes to avoid

- **Using the signed square root.** The demo code's extra step changes every gate value and does not match version 2 of the paper.
- **Sharing one key projection.** Every branch then computes the same key, and the gates can differ only through the hidden states.
- **Forgetting the head offsets.** Each head's ids index its own table, so they must be shifted to where that table starts in the stacked embedding table.
- **Padding on the wrong side.** Right or centred padding lets a position read later memories and breaks causality.
- **Ignoring the dilation.** Adjacent taps read overlapping n-grams instead of memories spaced by the largest order.
- **Applying SiLU before the convolution.** The activation belongs on the convolution output.
- **Dropping a residual.** Both the gated memory and the original hidden states are added to the convolution output.