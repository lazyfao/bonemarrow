<p align="center">
  <img src="https://raw.githubusercontent.com/lazyfao/bonemarrow/ascii/assets/bonemarrow.gif" width="320" alt="BoneMarrow">
</p>

# BoneMarrow

**Boot straight into a language model.** BoneMarrow turns an old x86-64 machine into a local AI terminal. It boots from UEFI and runs inference on the CPU. No operating system, GPU or cloud service required.

**How do you run a 71 GiB model on a server with 64 GiB of RAM?** You don’t load it all at once. The model chooses which parts it needs for each token. BoneMarrow fetches just the missing parts and keeps them in memory for reuse.

Got an old server or a retired workstation? Put it back to work. The tokens come slowly, but **slow is better than nothing** when you can run a 122-billion-parameter model on hardware you already own.

**BoneMarrow is in active development.** We’re testing the interactive build before releasing the source. If you’re into x86 assembly, UEFI or NVMe streaming, [join us](https://github.com/lazyfao/bonemarrow/issues). Help us get the first word on screen sooner.

## How it works

The engine is written in **C and x86-64 assembly**. It takes advantage of how a *mixture of experts* model works: each token needs only a fraction of the model’s weights.

In Qwen3.5-122B, each of the 48 layers chooses **8 of 256 experts** for the current token. BoneMarrow keeps the shared weights in RAM and reserves space for 6,400 of the model’s 12,288 routed experts.

When a selected expert is missing, the engine reads its three matrices from a raw NVMe image using UEFI Block I/O. It checks the weights against SHA-256 digests before using them. The engine locates each matrix by its byte offset, without a filesystem. Once the cache fills, the least recently used expert makes room for the next one.

## Bare-metal benchmark

One fixed prompt on a Lenovo server with two Xeon E5-2680 v4 processors, 64 GiB of RAM and a WD Blue SN5100 NVMe SSD. The test build used **one CPU core** for inference with Qwen3.5-122B-A10B `Q4_K_M`.

> Python: implement gcd(a,b) with Euclid for signed integers and zeros. Only code, no fences.

The model’s output, decoded without edits:

```python
def gcd(a, b):
    a = abs(a)
    b = abs(b)
    while b:
        a, b = b, a % b
    return a
```

The function passed **10/10 tests**, including negative inputs and `(0, 0)`. The result appeared about **15 minutes after restart**, including boot, loading and verification.

Of **28,416 expert requests**, the cache served **76.86%**. The SSD supplied the remaining **6,575**. Only **six** of those were reloads. A bigger cache would barely have helped this prompt.

[llm.asm](https://github.com/alesha-pro/llm.asm) inspired the bare-metal approach and contributed math and tokenizer routines. [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) inspired on-demand expert loading.
