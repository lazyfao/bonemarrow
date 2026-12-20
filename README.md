<p align="center">
  <a href="https://github.com/lazyfao/bonemarrow/tree/ascii/ascii"><img src="https://raw.githubusercontent.com/lazyfao/bonemarrow/ascii/assets/bonemarrow.gif" width="320" alt="BoneMarrow animated logo — view the ASCII frames and terminal player"></a>
</p>

# BoneMarrow

**Boot straight into a language model.** BoneMarrow turns an old x86-64 machine into a local AI terminal. You type a question, and the CPU writes back. No GPU or cloud service required.

**How do you fit a 71 GiB model into 44 GiB of RAM?** You don’t. Our old dual Xeon server had 62.76 GiB of usable memory. The model’s text weights alone took 71.27 GiB. Yet in a 44 GiB virtual machine, Qwen3.5-122B wrote a Python function and answered a follow-up about its own code.

The trick is knowing what can stay on the SSD. The model chooses which parts it needs as it goes. BoneMarrow fetches what’s missing and keeps recently used parts in memory. The same engine that runs the model also drives the virtual machine’s keyboard, screen and storage controller. There’s no guest operating system.

## Put your old hardware to work

At roughly one token a second, you can watch a `while` loop take shape. It takes patience. **Slow is better than nothing**, especially when the alternative is a perfectly good workstation sitting under a desk, switched off.

**BoneMarrow is in active development.** We’re testing the hardware build before publishing the engine source. For now, you can try the [terminal animation and Python player on the `ascii` branch](https://github.com/lazyfao/bonemarrow/tree/ascii/ascii).

Got a retired server, a spare NVMe drive or a knack for assembly? **[Tell us what you’d like to try](https://github.com/lazyfao/bonemarrow/issues).** Include your CPU, RAM and storage. We’d especially like help measuring the wait for the first word on different machines and finding ways to shorten it without changing the answer.

---

## Under the hood

BoneMarrow is written in **C and x86-64 assembly (NASM)**. The interactive VM targets two mixture-of-experts (MoE) models, both pinned to specific Unsloth `Q4_K_M` quantizations:

| Qwen3.5 model | Model image | Guest RAM | Cached experts |
|---|---:|---:|---:|
| 35B-A3B | 22.02 GB | 8 GiB | 2,048 |
| 122B-A10B | 76.54 GB | 44 GiB | 6,400 |

The Linux host runs QEMU/KVM and needs memory beyond the guest allocation. Both profiles use eight virtual CPUs with AVX2, FMA, F16C and XSAVE. The chat window holds 2,048 token positions, with up to 512 token selections per reply.

### How the 122B guest works

1. **Boot.** UEFI starts the engine. After `ExitBootServices`, BoneMarrow manages the framebuffer, PS/2 keyboard, worker CPUs and virtual NVMe queues.
2. **Route.** The engine tokenizes your prompt locally. At each of the 122B model’s 48 layers, a router selects 8 of 256 experts for the current token. Each expert is a small neural network with its own weights.
3. **Fetch.** Fixed weights stay in RAM. On a cache miss, the engine reads the expert’s three matrices from a read-only raw image. It needs no filesystem to find them. Seven workers verify data with SHA-256 while the next matrix loads. Only verified weights enter the calculation.
4. **Compute.** The CPUs split matrix work by row. The engine scores the next token, displays the selected text and repeats. `/clear` resets the conversation but keeps the weight cache warm.

**On physical hardware**, a separate experimental 122B build stays under UEFI and uses one CPU and firmware Block I/O. An earlier physical run generated the function below from a fixed prompt. That was not an interactive hardware test. The VM image is for virtual hardware only.

## Benchmark: two turns with Qwen3.5-122B

> Python: implement gcd(a,b) with Euclid for signed integers and zeros. Only code, no fences.

The model returned this function, unedited:

```python
def gcd(a, b):
    a = abs(a)
    b = abs(b)
    while b:
        a, b = b, a % b
    return a
```

It passed all ten test cases. Without clearing the conversation, we asked what its function returned for `(-54, 24)`. It answered `6`.

**Test setup:** two Xeon E5-2680 v4 processors, 62.76 GiB usable host RAM, NVMe storage. The 122B guest started each run with an empty expert cache. Both builds issued up to three reads at a time. The optimized build unpacked Q8 weights directly into CPU registers for the dot product and unrolled the SHA-256 loop.

| Measurement | Baseline | Fused Q8 + unrolled SHA-256 |
|---|---:|---:|
| Boot to ready | 66.62 s | 58.87 s |
| Submit to first code on screen | 54.51 s | **46.40 s** |
| Code generation | 0.87 tokens/s | **1.02 tokens/s** |
| Both replies, excluding boot and typing | 138.67 s | **116.28 s** |

The cache served **33,490 of 41,856 expert requests**. Even with an 80% hit rate, those two short turns pulled **47.70 GB** of expert weights from storage. That’s why the console shows read volume and time alongside tokens per second.

The optimized build took **16.15% less time** for the two replies. Both builds made the same 43 token choices, including both stops. Digests matched for all 109 routing steps, 43 score vectors and both conversation states.

We measured each build once on 18 December 2026, using diagnostic builds under the project’s former name, *Metalwork*. The numbers show what fit and how long one exchange took, not a speed guarantee or a comparison against a tuned Linux engine.

### Credits

[llm.asm](https://github.com/alesha-pro/llm.asm) inspired the bare-metal approach and contributed math and tokenizer routines. [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) inspired on-demand expert loading.
