---
share: true
layout: post
title: "Ugly but fast dot product"
category: llm
---

A core linear algebra primitive used almost everywhere in machine learning is matrix multiplication. Given two matrices $$A \in \mathbb{R}^{m \times k}$$ and $$B \in \mathbb{R}^{k \times n}$$, every entry of their product $$C = A B$$ is the dot product between the $$i$$-th row of $$A$$ and the $$j$$-th column of $$B$$:

$$
C_{i,j} = \langle A_{i,:}, B_{:,j} \rangle = \sum_{l=0}^{k-1} A_{i,l} B_{l,j}
$$

Because of this structure, when writing CPU-based matrix multiplication kernels, it is common to experiment first with dot-product kernels.

In its most trivial form, a Rust dot-product kernel looks like this:

```rust
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
```

Benchmarked on two 5,120-element `f32` slices on an Apple M4 Pro, this implementation runs at about **4.2 GFLOP/s** (more on what GFLOP/s measures later; for now, treat it simply as a measure of throughput).

Now replace that one-liner with a much uglier version of the exact same operation:

```rust
fn dot<const LANES: usize>(a: &[f32], b: &[f32]) -> f32 {
    let (a_chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();

    let mut acc = [0.0f32; LANES];
    for (a_chunk, b_chunk) in a_chunks.iter().zip(b_chunks) {
        for lane in 0..LANES {
            acc[lane] += a_chunk[lane] * b_chunk[lane];
        }
    }

    let mut sum = 0.0f32;
    for (x, y) in a_tail.iter().zip(b_tail) {
        sum += x * y;
    }
    for lane in acc {
        sum += lane;
    }
    sum
}
```

With `LANES = 16`, throughput balloons from **4.2 GFLOP/s** to **49.7 GFLOP/s**, nearly twelve times faster for doing the same math. How is that possible?

## Roofline model and arithmetic intensity

Accessing memory is expensive, so a good algorithm tries to squeeze as many useful operations as possible out of each byte loaded from memory. When looking at arithmetic kernels, two main axes separate one workload from another: how many bytes the numerical type occupies (higher precision requires more bytes), and how much computation the operation actually performs on those bytes.

Some operations do a lot of math per byte loaded, while others move a lot of bytes for very little math. To capture this, we measure **arithmetic intensity**, defined as FLOP/byte, which splits workloads into two regimes:

- **Memory-bound** (low FLOP/byte): loaded bytes dominate FLOPs, so the processor spends most of its time waiting for data.
- **Compute-bound** (high FLOP/byte): FLOPs dominate loaded bytes, so the processor spends most of its time busy executing instructions.

Knowing which regime an operation falls into guides optimization. For memory-bound workloads, you want to extract as much work as possible from every byte loaded, so memory layout and access patterns pay off far more than shaving off a few instructions. For compute-bound workloads, you are already doing heavy work per byte, so reducing the number of operations or executing them faster pays off more, even at the expense of extra memory (such as caching intermediate results).

Take the dot product of two `f32` (4-byte) vectors of length $$N$$. Computing it requires $$N$$ multiplications and $$N - 1$$ additions, for $$2N - 1$$ FLOPs in total. Meanwhile, we load two 4-byte floats per pair and write a single 4-byte scalar result, for $$2 \cdot 4N + 4 = 4(2N + 1)$$ bytes of traffic. Therefore, the arithmetic intensity of a reasonable implementation of this operation would be:

$$
\frac{2N - 1}{4(2N + 1)} \xrightarrow{N \to \infty} \frac{1}{4} = 0.25\text{ FLOP/byte}
$$

Because this ratio stays flat at `0.25 FLOP/byte` regardless of $$N$$, the dot product is a textbook memory-bound operation. Notice also how precision interacts with it: switching from `f32` to `f64` (8 bytes) cuts the ceiling in half to `0.125 FLOP/byte`.

Multiplying arithmetic intensity ($$\text{FLOP/byte}$$) by memory bandwidth ($$\text{GB/s}$$) yields the maximum floating-point throughput the memory subsystem can feed, measured in **GFLOP/s**. Together with the processor's peak compute rate, this forms the **roofline model**:

$$
\text{Throughput (GFLOP/s)} \le \min\!\big(\text{Peak Compute},\; \text{Bandwidth (GB/s)} \times \text{Arithmetic Intensity (FLOP/byte)}\big)
$$

Solving the memory term for bandwidth turns GFLOP/s into a way to check whether we are actually using what the hardware offers. Our naive dot-product kernel runs at 4.2 GFLOP/s with an arithmetic intensity of 0.25 FLOP/byte, which implies an effective streaming bandwidth of only **~16.8 GB/s**. By contrast, the ugly kernel at 49.7 GFLOP/s is streaming at **~199 GB/s** (our two 5,120-element `f32` slices take 40 KB, fitting inside the Apple M4 Pro's 128 KB L1 cache). The naive kernel is nowhere near the memory roof, which means execution itself is stalling long before bandwidth becomes the bottleneck.

## SIMD, LLVM, and autovectorization

A CPU does not do arithmetic directly on main memory. It first loads numbers into **registers**, small, fast storage slots sitting right inside the core. In regular scalar code, one instruction handles one number at a time: it loads a single `f32` into a register like `s0`, runs one multiply or add, and writes one result back.

Modern CPUs also have wider **vector registers** that hold several numbers side by side, each in its own **lane**. A **SIMD** (Single Instruction, Multiple Data) instruction applies the same operation to all of those lanes at once. On Apple Silicon, ARM's NEON unit gives us 128-bit registers (`v0` through `v31`), so a single register fits four `f32` values, two `f64` values, or eight `f16` values. One load (`ldr q0, [...]`) pulls four adjacent `f32`s from memory together, and one `fmul.4s` multiplies four pairs in lockstep: lane 0 with lane 0, lane 1 with lane 1, and so on. Notice how precision taxes us twice here: switching from `f32` to `f64` halves both arithmetic intensity and the number of lanes that fit in a register.

SIMD works best on **vertical** operations, where each lane only interacts with the same lane in another register. Adding lanes together **horizontally** into a single number is a separate, slower step. Good SIMD loops stay vertical for as long as possible and collapse the lanes only once at the end.

{% include simd-operation-animation.html %}

Normally, you do not have to write SIMD instructions by hand. When you compile Rust, `rustc` checks your code and translates it into an intermediate form, then hands it to **LLVM**, the compiler backend that optimizes it and emits machine assembly. One of LLVM's jobs is **autovectorization**: it looks at ordinary scalar loops and tries to rewrite them using SIMD instructions automatically. There is one catch, though. LLVM is only allowed to do this if it can prove that the vectorized version always produces the exact same result as the original scalar loop.

Because all of this happens behind the scenes, you cannot tell from Rust code alone whether LLVM vectorized a loop. To see the actual assembly instead of guessing, I used [`cargo-codegen`](https://github.com/fedemagnani/codegen), a small Cargo tool I built that compiles probe functions the way a downstream crate would and prints their instruction counts and `aarch64` assembly.
