---
share: true
layout: post
title: "Ugly (but fast) dot product"
category: llm
---

## TL;DR

- The dot product is memory-bound. The roofline model shows how much room is left to optimize it.
- Floating-point addition is not associative under IEEE 754, so `((a + b) + c) + d != (a + b) + (c + d)`:
  - The compiler cannot regroup the sums, because that could change the result. This blocks autovectorization of the additions.
  - Every addition has to wait for the previous one. This dependency chain stops the CPU from pipelining them.
- Keeping the partial sums in separate lanes lets the autovectorizer put them in SIMD registers, four `f32` per register.
  - One instruction then updates four partial sums, and separate registers can be pipelined independently.
  - More vector registers make the loop faster until:
    - memory bandwidth cannot feed the pipeline
    - registers spill to the stack
    - on short vectors, the final horizontal sum dominates.

---

Matrix multiplication is behind most of machine learning. Take two matrices $$A \in \mathbb{R}^{m \times k}$$ and $$B \in \mathbb{R}^{k \times n}$$. Each entry of their product $$C = A B$$ is the dot product of the $$i$$-th row of $$A$$ with the $$j$$-th column of $$B$$:

$$
C_{i,j} = \langle A_{i,:}, B_{:,j} \rangle = \sum_{l=0}^{k-1} A_{i,l} B_{l,j}
$$

So when people write matrix multiplication kernels for the CPU, they often start by experimenting with the dot product.

The simplest dot product in Rust looks like this:

<a id="naive-kernel"></a>

```rust
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
```

I benchmarked it on two `f32` slices of 5,120 elements on an Apple M4 Pro. It runs at about **4.2 GFLOP/s**. I will explain GFLOP/s in a moment. For now, read it as a measure of speed.

Here is a much uglier version of the same math:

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

With `LANES = 16`, throughput goes from **4.2 GFLOP/s** to **49.7 GFLOP/s**. That is almost twelve times faster for the same computation. WTF???

## Roofline model and arithmetic intensity

Reading memory is expensive, so a good algorithm tries to get as much work as it can out of every byte it loads. Two things decide how much work that is: the size of the numeric type (since higher precision takes more bytes) and what the operation does with the numbers.

Some operations do a lot of math per byte. Others move a lot of bytes for very little math. This ratio is called **arithmetic intensity**, and it is measured in FLOP/byte. It splits workloads into two groups:

- **Memory-bound**: FLOP/byte is low, so the CPU spends most of its time waiting for data.
- **Compute-bound**: FLOP/byte is high, so the CPU spends most of its time doing arithmetic.

Knowing which group you are in tells you where to spend effort. For a memory-bound operation, memory layout and access patterns matter much more than saving a few instructions. For a compute-bound operation, it pays to do fewer operations or run them faster, even if that costs extra memory to cache intermediate results.

Take the dot product of two `f32` vectors of length $$N$$. Each `f32` is 4 bytes, so we load $$2 \cdot 4N$$ bytes of input. We write one 4-byte result, which makes $$4(2N + 1)$$ bytes in total. We do $$N$$ multiplications and $$N - 1$$ additions, so $$2N - 1$$ FLOPs. The arithmetic intensity is:

$$
\frac{2N - 1}{4(2N + 1)} \xrightarrow{N \to \infty} \frac{1}{4} = 0.25\text{ FLOP/byte}
$$

However large $$N$$ gets, the ratio never goes above `0.25 FLOP/byte`. That is low, so the dot product is memory-bound. More precision makes it worse: with 8-byte `f64` the ratio halves to `0.125 FLOP/byte`.

Multiply arithmetic intensity by memory bandwidth and you get the highest floating-point rate the memory can feed. FLOP/byte times GB/s gives **GFLOP/s**. Add the CPU's peak compute speed and you have the **roofline model**:

<a id="roofline-formula"></a>

$$
\text{Throughput (GFLOP/s)} \le \min\!\big(\text{Peak Compute},\; \text{Bandwidth (GB/s)} \times \text{Arithmetic Intensity (FLOP/byte)}\big)
$$

The formula also works backwards. It tells us how much of the hardware we are using. At 4.2 GFLOP/s and 0.25 FLOP/byte, the [naive dot product](#naive-kernel) streams data at only **~16.8 GB/s**. The [ugly kernel](#lanes-kernel) at 49.7 GFLOP/s reaches **~199 GB/s**. It can go that fast because the two slices take 40 KB and fit in the M4 Pro's 128 KB L1 cache. The naive version is far below the memory roof, so something else is slowing it down.

The roofline is easier to read as a chart. The vertical gap between a kernel and the roof is the speed it has left to gain. Both kernels below have the same arithmetic intensity, `0.25 FLOP/byte`. The [ugly kernel](#lanes-kernel) just does more operations per second, thanks to SIMD and pipelining. That moves its dot straight up until it touches the roof, which is the best we can do at this intensity.

{% include roofline-diagram.html %}

## SIMD, LLVM, and autovectorization

A CPU does not do arithmetic directly on main memory. It first loads numbers into **registers**, which are small, fast storage slots inside the core. In plain scalar code, one instruction handles one number. It loads a single `f32` into a register like `s0`, does one multiply or add, and writes one result back.

Modern CPUs also have wider **vector registers**. They hold several numbers side by side, each in its own **lane**. A **SIMD** instruction applies the same operation to all the lanes at once. The name stands for "Single Instruction, Multiple Data". On Apple Silicon, ARM's NEON gives us 32 registers of 128 bits each, named `v0` through `v31`. One register fits four `f32` values or two `f64` values. A single `ldr q0, [...]` pulls four adjacent `f32`s from memory. A single `fmul.4s` multiplies four pairs: lane 0 with lane 0, lane 1 with lane 1, and so on. So precision costs us twice. Going from `f32` to `f64` halves the arithmetic intensity and also halves the lanes per register.

SIMD works best on **vertical** operations, where each lane only talks to the same lane in another register. Adding the lanes of one register together is a **horizontal** operation, and it is a separate, slower step. A good SIMD loop stays vertical as long as it can and collapses the lanes once, at the end.

{% include simd-operation-animation.html %}

Usually you do not write SIMD instructions by hand. `rustc` translates your code into an intermediate form and hands it to **LLVM**. LLVM is the compiler backend that optimizes the code and emits assembly. One of its jobs is **autovectorization**: it takes ordinary scalar loops and tries to rewrite them with SIMD instructions. There is a catch. LLVM may only do this if it can prove the vectorized loop gives exactly the same result as the scalar one.

You cannot tell from the Rust code whether LLVM vectorized a loop. To read the assembly instead of guessing, I used [`cargo-codegen`](https://github.com/fedemagnani/codegen), a small Cargo tool I built. It compiles probe functions the way a downstream crate would, then prints their instruction counts and `aarch64` assembly.

## Why LLVM cannot vectorize the naive kernel

Here is the hot loop that `cargo-codegen` prints for the [naive `f32` dot product](#naive-kernel):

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

LLVM did vectorize the loads and the products. It could use `fmul.4s` because each `a[i] * b[i]` is independent of the others. But then it unpacks every lane back into scalar registers and runs 16 `fadd` instructions into `s0`, one after another.

So the products are vectorized and the sums are not. The reason is the IEEE 754 floating-point standard. Floats round after every operation, so floating-point addition is not associative:

$$
((a + b) + c) + d \neq (a + b) + (c + d)
$$

You can check this in Rust. `((1e20_f32 + 1.0) + -1e20_f32) + 1.0` gives `1.0`. `(1e20_f32 + 1.0) + (-1e20_f32 + 1.0)` gives `0.0`, because each `1.0` is rounded away when it is added to something as big as `1e20`.

The two sides of the inequality are two different ways of doing the work. The left side, `((a + b) + c) + d`, is one strict left-to-right chain. That is the order `Iterator::sum` asks for on `f32`. You have to finish `a + b` before adding `c`, and finish that before adding `d`. The right side, `(a + b) + (c + d)`, splits the work into two independent sums that only meet at the end. Parallel sums need exactly this regrouping. But regrouping can produce a different float, so LLVM is not allowed to do it.

Now compare with the [`LANES` kernel](#lanes-kernel). There is no single running total anymore. The partial sums sit in separate lanes of `acc = [0.0f32; LANES]`, and the loop walks fixed-size chunks from `as_chunks::<LANES>()`. Each lane is already its own sum, so LLVM has nothing to regroup. It can put the lanes in NEON registers, four `f32` partial sums per register. In the hot loop, both the multiplies and the additions now stay vertical across four vector registers, `v0` through `v3`:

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

Scalar left-to-right additions only remain outside the hot loop. One pass handles the small tail that did not fill a chunk. Another folds the lanes of `v0` through `v3` into a single `f32` at the very end.

This explains why the ugly kernel vectorizes. It does not explain all of the speedup. A NEON register holds four `f32` values, so SIMD alone should give at most 4x. The `LANES = 16` kernel is almost 12x faster. The rest comes from pipelining.

## Dependency chains and CPU pipelining

A modern CPU core does not wait for one instruction to finish before starting the next. It splits each instruction into stages, like an assembly line, so it can start a new one every cycle while earlier ones are still in progress. This is **CPU pipelining**. A core also has several execution units, so it can start several independent instructions in the same cycle.

This stops working when an instruction needs the result of the one before it. Such a sequence is called a **dependency chain**, and `((a + b) + c) + d` is exactly that. Look back at the [naive assembly](#naive-asm). All 16 scalar `fadd` instructions write into the same register, `s0`. Each addition waits for the previous one, and the other execution units sit idle. An M4 Pro runs at about 4.5 GHz and an `fadd` takes 2 cycles. So the chain finishes one element, which is two FLOPs, every two cycles. That caps throughput near 4.5 GFLOP/s, about where the naive kernel landed.

Now look back at the [`LANES = 16` assembly](#lanes-asm). Here we get two layers of parallelism:

- Each `fadd.4s` updates four partial sums in one instruction.
- The four `fadd.4s` write to separate registers, `v0` through `v3`, so they do not depend on each other.

The CPU can start several of them in the same cycle and keep its execution units busy.

In general, more vector registers means more batches in flight at once. The speedup does not grow forever, though. At some point memory bandwidth becomes the bottleneck. Extra SIMD instructions then just wait for data, as the [roofline formula](#roofline-formula) predicts. With even more registers, the accumulators no longer fit and spill to the stack. And on short vectors, the final horizontal sum over all the lanes costs more than the loop saves.

{% include pipelining-diagram.html %}

Before the numbers, two terms need separating. `LANES` is the total number of partial sums in `acc`. One 128-bit NEON register holds four `f32` values, so the kernel uses `LANES / 4` **vector accumulators**. Each one is an independent dependency chain. With `LANES = 16`, the 16 partial sums live in four vector registers, `v0` through `v3`.

Here is how the kernel scales with `LANES` on an Apple M4 Pro, in GFLOP/s:

| Kernel | Vector accumulators (`LANES / 4`) | `k = 64` | `k = 1280` | `k = 5120` | Speedup at `5120` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | scalar | 5.7 | 3.7 | 4.2 | 1.0x |
| `LANES = 4` | 1 | 10.9 | 10.5 | 10.3 | 2.4x |
| `LANES = 8` | 2 | 38.4 | 31.4 | 27.6 | 6.5x |
| `LANES = 16` | 4 | 32.1 | 46.3 | 49.7 | 11.7x |
| `LANES = 32` | 8 | 21.5 | 40.2 | 48.0 | 11.3x |
| `LANES = 64` | 16 | 10.9 | 24.7 | 27.7 | 6.5x |

- **`LANES = 8` to `16`:** throughput at `k = 5120` nearly doubles, from 27.6 to 49.7 GFLOP/s. The only change is pipelining four vector accumulators instead of two.
- **`LANES = 32` and `64`:** at 32, throughput flattens against the L1 bandwidth roof of about 200 GB/s. At 64 it drops to 27.7 GFLOP/s, because 16 live accumulators spill to the stack.
- **Short vectors (`k = 64`):** `LANES = 8` wins. Folding the extra lanes at the end costs more than the faster loop saves.

The ugly kernel is fast because it tells LLVM two things that IEEE 754 does not let it decide on its own. The first is that the sum can be split across lanes. The second is how many independent chains to run.
