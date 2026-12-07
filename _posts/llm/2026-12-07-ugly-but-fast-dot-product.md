---
share: true
layout: post
title: "Ugly but fast dot product"
category: llm
---

Matrix multiplication sits behind almost everything in machine learning. Given two matrices $$A \in \mathbb{R}^{m \times k}$$ and $$B \in \mathbb{R}^{k \times n}$$, each entry of their product $$C = A B$$ is simply the dot product of the $$i$$-th row of $$A$$ with the $$j$$-th column of $$B$$:

$$
C_{i,j} = \langle A_{i,:}, B_{:,j} \rangle = \sum_{l=0}^{k-1} A_{i,l} B_{l,j}
$$

Because of this, when people write CPU matrix multiplication kernels, they often start by experimenting with dot-product kernels.

In its simplest form, a Rust dot product looks like this:

```rust
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
```

Benchmarked on two 5,120-element `f32` slices on an Apple M4 Pro, this runs at about **4.2 GFLOP/s**. We will look closely at what GFLOP/s means in a moment; for now, just read it as a measure of speed.

Now replace that one-liner with a much uglier version of the same math:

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

With `LANES = 16`, throughput jumps from **4.2 GFLOP/s** to **49.7 GFLOP/s**, nearly twelve times faster for doing the same computation. How is that possible?

## Roofline model and arithmetic intensity

Accessing memory is expensive, so a good algorithm tries to squeeze as much work as possible out of every byte it loads. Two things mostly shape how much work you get per byte: the size of the numerical type (higher precision takes more bytes) and what the operation itself does with those numbers.

Some operations do plenty of math for every byte they read, while others move a lot of bytes for very little math. We measure this ratio as **arithmetic intensity**, written in FLOP/byte. It separates workloads into two regimes:

- **Memory-bound** (low FLOP/byte): memory traffic dominates, so the CPU spends most of its time waiting for data.
- **Compute-bound** (high FLOP/byte): arithmetic dominates, so the CPU spends most of its time busy executing instructions.

Knowing which side you are on tells you where to spend your effort. For a memory-bound operation, better memory layouts and access patterns matter far more than saving a few instructions. For a compute-bound operation, you are already doing heavy math per byte, so cutting down the number of operations or running them faster pays off, even if it costs extra memory for caching intermediate results.

Consider the dot product of two `f32` vectors of length $$N$$. Since each `f32` is 4 bytes, we load $$2 \cdot 4N$$ bytes of input and write a single 4-byte scalar result, for $$4(2N + 1)$$ bytes in total. Along the way we perform $$N$$ multiplications and $$N - 1$$ additions, or $$2N - 1$$ FLOPs. That gives an arithmetic intensity of:

$$
\frac{2N - 1}{4(2N + 1)} \xrightarrow{N \to \infty} \frac{1}{4} = 0.25\text{ FLOP/byte}
$$

No matter how large $$N$$ gets, this ratio stays flat at `0.25 FLOP/byte`, making the dot product a textbook memory-bound operation. Precision pulls it down even further: switching from `f32` to 8-byte `f64` cuts the ratio in half to `0.125 FLOP/byte`.

Multiply arithmetic intensity ($$\text{FLOP/byte}$$) by memory bandwidth ($$\text{GB/s}$$) and you get the highest floating-point rate the memory system can sustain, measured in **GFLOP/s**. Together with the CPU's peak compute speed, this gives the **roofline model**:

$$
\text{Throughput (GFLOP/s)} \le \min\!\big(\text{Peak Compute},\; \text{Bandwidth (GB/s)} \times \text{Arithmetic Intensity (FLOP/byte)}\big)
$$

We can also read that formula backwards to check how much of the hardware we are actually using. At 4.2 GFLOP/s and 0.25 FLOP/byte, the naive dot product is effectively streaming data at only **~16.8 GB/s**. The ugly kernel at 49.7 GFLOP/s reaches **~199 GB/s**, since two 5,120-element `f32` slices take 40 KB and fit comfortably inside the Apple M4 Pro's 128 KB L1 cache. The naive version is nowhere near the memory roof, so something in execution itself must be holding it back.

## SIMD, LLVM, and autovectorization

A CPU does not do arithmetic directly on main memory. It first loads numbers into **registers**, small, fast storage slots sitting right inside the core. In regular scalar code, one instruction handles one number at a time: it loads a single `f32` into a register like `s0`, runs one multiply or add, and writes one result back.

Modern CPUs also have wider **vector registers** that hold several numbers side by side, each in its own **lane**. A **SIMD** (Single Instruction, Multiple Data) instruction applies the same operation to all of those lanes at once. On Apple Silicon, ARM's NEON unit gives us 128-bit registers (`v0` through `v31`), so a single register fits four `f32` values, two `f64` values, or eight `f16` values. One load (`ldr q0, [...]`) pulls four adjacent `f32`s from memory together, and one `fmul.4s` multiplies four pairs in lockstep: lane 0 with lane 0, lane 1 with lane 1, and so on. Notice how precision taxes us twice here: switching from `f32` to `f64` halves both arithmetic intensity and the number of lanes that fit in a register.

SIMD works best on **vertical** operations, where each lane only interacts with the same lane in another register. Adding lanes together **horizontally** into a single number is a separate, slower step. Good SIMD loops stay vertical for as long as possible and collapse the lanes only once at the end.

{% include simd-operation-animation.html %}

Normally, you do not have to write SIMD instructions by hand. When you compile Rust, `rustc` checks your code and translates it into an intermediate form, then hands it to **LLVM**, the compiler backend that optimizes it and emits machine assembly. One of LLVM's jobs is **autovectorization**: it looks at ordinary scalar loops and tries to rewrite them using SIMD instructions automatically. There is one catch, though. LLVM is only allowed to do this if it can prove that the vectorized version always produces the exact same result as the original scalar loop.

Because all of this happens behind the scenes, you cannot tell from Rust code alone whether LLVM vectorized a loop. To see the actual assembly instead of guessing, I used [`cargo-codegen`](https://github.com/fedemagnani/codegen), a small Cargo tool I built that compiles probe functions the way a downstream crate would and prints their instruction counts and `aarch64` assembly.
