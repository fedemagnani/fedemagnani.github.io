---
share: true
layout: post
title: "Ugly (but fast) dot product"
category: llm
---

## TL;DR

- The dot product is a memory-bound operation, and the roofline model gives you a visual sense of how much headroom you have left to optimize it.
- Floating-point addition is not associative under IEEE 754, so `((a + b) + c) + d != (a + b) + (c + d)`:
  - You cannot parallelize intermediate sums because regrouping them changes the result, blocking autovectorization and SIMD.
  - It creates a dependency chain where `c` and `d` must wait for `a + b`, breaking CPU pipelining and wasting cycles.
- Storing intermediate results in separate lanes hints the autovectorizer to use SIMD registers, each holding up to four `f32` partial sums.
    - That enables both SIMD (four partial sums in one instruction) and pipelining across batches of four written to independent vector registers.
    - Adding more vector registers speeds up the loop until:
        - memory bandwidth stalls the pipeline waiting for data 
        - registers spill to the stack
        - on short vectors the final horizontal sum dominates.

---

Matrix multiplication sits behind almost everything in machine learning. Given two matrices $$A \in \mathbb{R}^{m \times k}$$ and $$B \in \mathbb{R}^{k \times n}$$, each entry of their product $$C = A B$$ is simply the dot product of the $$i$$-th row of $$A$$ with the $$j$$-th column of $$B$$:

$$
C_{i,j} = \langle A_{i,:}, B_{:,j} \rangle = \sum_{l=0}^{k-1} A_{i,l} B_{l,j}
$$

Because of this, when people write CPU matrix multiplication kernels, they often start by experimenting with dot-product kernels.

In its simplest form, a Rust dot product looks like this:

<a id="naive-kernel"></a>

```rust
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
```

Benchmarked on two 5,120-element `f32` slices on an Apple M4 Pro, this runs at about **4.2 GFLOP/s**. We will look closely at what GFLOP/s means in a moment; for now, just read it as a measure of speed.

Now replace that one-liner with a much uglier version of the same math:

<a id="lanes-kernel"></a>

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

<a id="roofline-formula"></a>

$$
\text{Throughput (GFLOP/s)} \le \min\!\big(\text{Peak Compute},\; \text{Bandwidth (GB/s)} \times \text{Arithmetic Intensity (FLOP/byte)}\big)
$$

We can also read that formula backwards to check how much of the hardware we are actually using. At 4.2 GFLOP/s and 0.25 FLOP/byte, the [naive dot product](#naive-kernel) is effectively streaming data at only **~16.8 GB/s**. The [ugly kernel](#lanes-kernel) at 49.7 GFLOP/s reaches **~199 GB/s**, since two 5,120-element `f32` slices take 40 KB and fit comfortably inside the Apple M4 Pro's 128 KB L1 cache. The naive version is nowhere near the memory roof, so something in execution itself must be holding it back.

Plotted on a chart, the roofline model gives you an immediate visual feeling of how much headroom you have left to optimize: the vertical gap between your kernel and the roof is the performance still on the table. Both kernels below keep the exact same arithmetic intensity, `0.25 FLOP/byte`. The [ugly kernel](#lanes-kernel) simply performs far more operations per second thanks to SIMD and pipelining, shifting the dot straight up until it touches the roof, which is the best we can do at this arithmetic intensity.

{% include roofline-diagram.html %}

## SIMD, LLVM, and autovectorization

A CPU does not do arithmetic directly on main memory. It first loads numbers into **registers**, small, fast storage slots sitting right inside the core. In regular scalar code, one instruction handles one number at a time: it loads a single `f32` into a register like `s0`, runs one multiply or add, and writes one result back.

Modern CPUs also have wider **vector registers** that hold several numbers side by side, each in its own **lane**. A **SIMD** (Single Instruction, Multiple Data) instruction applies the same operation to all of those lanes at once. On Apple Silicon, ARM's NEON unit gives us 128-bit registers (`v0` through `v31`), so a single register fits four `f32` values, two `f64` values, or eight `f16` values. One load (`ldr q0, [...]`) pulls four adjacent `f32`s from memory together, and one `fmul.4s` multiplies four pairs in lockstep: lane 0 with lane 0, lane 1 with lane 1, and so on. Notice how precision taxes us twice here: switching from `f32` to `f64` halves both arithmetic intensity and the number of lanes that fit in a register.

SIMD works best on **vertical** operations, where each lane only interacts with the same lane in another register. Adding lanes together **horizontally** into a single number is a separate, slower step. Good SIMD loops stay vertical for as long as possible and collapse the lanes only once at the end.

{% include simd-operation-animation.html %}

Normally, you do not have to write SIMD instructions by hand. When you compile Rust, `rustc` checks your code and translates it into an intermediate form, then hands it to **LLVM**, the compiler backend that optimizes it and emits machine assembly. One of LLVM's jobs is **autovectorization**: it looks at ordinary scalar loops and tries to rewrite them using SIMD instructions automatically. There is one catch, though. LLVM is only allowed to do this if it can prove that the vectorized version always produces the exact same result as the original scalar loop.

Because all of this happens behind the scenes, you cannot tell from Rust code alone whether LLVM vectorized a loop. To see the actual assembly instead of guessing, I used [`cargo-codegen`](https://github.com/fedemagnani/codegen), a small Cargo tool I built that compiles probe functions the way a downstream crate would and prints their instruction counts and `aarch64` assembly.

## Why LLVM cannot vectorize the naive kernel

Let us look at the hot loop `cargo-codegen` prints for the [naive `f32` dot product](#naive-kernel):

<a id="naive-asm"></a>

```nasm
L5:
    ldp     q1, q2, [x11, #-32]
    ldp     q3, q4, [x11], #64
    ldp     q5, q6, [x12, #-32]
    ldp     q7, q16, [x12], #64
    fmul.4s v1, v1, v5
    mov     s5, v1[3]
    mov     s17, v1[2]
    mov     s18, v1[1]
    ; ... same fmul.4s and unpack for v2, v3, v4 ...
    fadd    s0, s0, s1
    fadd    s0, s0, s18
    fadd    s0, s0, s17
    fadd    s0, s0, s5
    ; ... 12 more serial fadd instructions into s0 ...
    subs    x13, x13, #16
    b.ne    L5
```

Look at what LLVM did here. It actually vectorized the loads and the products with `fmul.4s`, because every multiplication `a[i] * b[i]` is independent of the others. Right after that, however, it unpacks every single lane back into scalar registers and runs 16 serial `fadd` instructions into `s0`, one after another.

It vectorized the products, but refused to vectorize the sums. The reason is the IEEE 754 floating-point standard. Because floats round after every operation, floating-point addition is not associative:

$$
((a + b) + c) + d \neq (a + b) + (c + d)
$$

You can verify this in one line of Rust. `((1e20_f32 + 1.0) + -1e20_f32) + 1.0` gives `1.0`, while `(1e20_f32 + 1.0) + (-1e20_f32 + 1.0)` gives `0.0` because both `1.0` terms vanish when rounded next to `1e20` and `-1e20`.

Notice what the two sides of that inequality mean. On the left, `((a + b) + c) + d` is one strict left-to-right chain, which is the exact order `Iterator::sum` asks for on `f32`. You must finish `a + b` before you can add `c`, and finish that before you can add `d`. On the right, `(a + b) + (c + d)` splits the work into independent intermediate sums that only meet at the end. Regrouping the left side into the right side is exactly what parallelizing sums requires, yet doing so can produce a different float, so LLVM is not allowed to do it.

Now compare that with the [`LANES` kernel](#lanes-kernel). Instead of one running total, we store intermediate results in separate lanes inside `acc = [0.0f32; LANES]` and walk fixed chunks from `as_chunks::<LANES>()`. That explicitly hints the autovectorizer to use NEON SIMD registers, each holding four `f32` intermediate results at once. Inside the hot loop, LLVM now keeps both the multiplies and the additions vertical across four vector registers `v0` through `v3`:

<a id="lanes-asm"></a>

```nasm
L1:
    ldp     q5, q4, [x10]
    ldp     q6, q7, [x10, #32]
    ldp     q17, q16, [x11]
    ldp     q18, q19, [x11, #32]
    fmul.4s v7, v7, v19
    fmul.4s v5, v5, v17
    fmul.4s v4, v4, v16
    fmul.4s v6, v6, v18
    fadd.4s v1, v6, v1
    fadd.4s v3, v4, v3
    fadd.4s v2, v5, v2
    fadd.4s v0, v7, v0
    add     x11, x11, #64
    add     x10, x10, #64
    subs    x9, x9, #1
    b.ne    L1
```

We only fall back to left-to-right scalar additions outside the hot loop: once for the small remainder slice that did not fill a chunk, and once at the very end to fold the lanes of `v0` through `v3` horizontally into a single `f32`.

That explains why the ugly kernel vectorizes, and leaves one puzzle behind. A NEON register fits only four `f32` values, which should buy at most a 4x speedup, yet our `LANES = 16` kernel runs almost 12x faster. Where does the rest come from?

## Dependency chains and CPU pipelining

Modern CPU cores do not wait for one instruction to finish before starting the next. Like an assembly line, **CPU pipelining** splits each instruction into stages so the core can start a new instruction every cycle while earlier ones are still in flight. A core also has multiple execution units, so it can even start several independent instructions in the very same cycle.

This breaks down whenever one instruction needs the result of the one right before it. That sequence is called a **dependency chain**, and it is the exact shape of `((a + b) + c) + d`: you can add `c` and `d` only after you finish `a + b`. Look back at the [naive assembly](#naive-asm). All 16 scalar `fadd` instructions write into the same register `s0`, forming one long dependency chain where every addition waits for the previous one and wastes CPU cycles. On an Apple M4 Pro running around 4.5 GHz, a 2-cycle `fadd` latency retires one element every two cycles, capping throughput near 4.5 GFLOP/s, right where our naive kernel landed.

Now look back at the [`LANES = 16` assembly](#lanes-asm). Autovectorization gives us two layers of parallelism at once: 
- each `fadd.4s` computes four intermediate results in a single CPU instruction. 
- those batches of four intermediate results are written to separate vector registers, `v0` through `v3`, so they do not depend on each other at all. 

The CPU can pipeline them back to back and issue multiple batches of four in the same cycle, keeping its execution units busy.

In general, the more vector registers we use, the more batches the CPU can pipeline in parallel. That speedup cannot grow forever, though. Eventually memory bandwidth (bytes per second) becomes the bottleneck and extra pipelined SIMD instructions stall waiting for data against the [roofline formula](#roofline-formula). Push the register count even further and live accumulators spill onto the stack, while on short vectors the final horizontal sum across all lanes ends up costing more than computing the intermediate results.

{% include pipelining-diagram.html %}

Before looking at the numbers, it helps to separate two terms in our [`LANES` kernel](#lanes-kernel). `LANES` is the total number of partial sums in `acc`. Since one 128-bit NEON register holds four `f32` values, the number of **vector accumulators** (and therefore independent dependency chains) is `LANES / 4`. With `LANES = 16`, those 16 partial sums live across four vector registers, `v0` through `v3`.

Here is how the kernel scales on an Apple M4 Pro across different values of `LANES`, measured in GFLOP/s:

| Kernel | Vector accumulators (`LANES / 4`) | `k = 64` | `k = 1280` | `k = 5120` | Speedup at `5120` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | scalar | 5.7 | 3.7 | 4.2 | 1.0x |
| `LANES = 4` | 1 | 10.9 | 10.5 | 10.3 | 2.4x |
| `LANES = 8` | 2 | 38.4 | 31.4 | 27.6 | 6.5x |
| `LANES = 16` | 4 | 32.1 | 46.3 | 49.7 | 11.7x |
| `LANES = 32` | 8 | 21.5 | 40.2 | 48.0 | 11.3x |
| `LANES = 64` | 16 | 10.9 | 24.7 | 27.7 | 6.5x |

- **`LANES = 8` to `16`:** throughput at `k = 5120` nearly doubles from 27.6 to 49.7 GFLOP/s purely from pipelining four vector accumulators instead of two.
- **`LANES = 32` and `64`:** throughput plateaus against the L1 bandwidth roof (~200 GB/s), then drops to 27.7 GFLOP/s as 16 live vector accumulators spill registers to the stack.
- **Short vectors (`k = 64`):** `LANES = 8` wins because the fixed cost of folding extra lanes horizontally at the end outweighs the loop speedup.

The ugly dot product is therefore not a workaround for slow Rust iterators. It simply tells LLVM two things IEEE 754 stops it from deciding on its own: that it may split one sum across parallel lanes, and how many independent chains to keep in flight.
