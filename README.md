<p align="center">
  <img src="https://raw.githubusercontent.com/lazyfao/bonemarrow/ascii/assets/bonemarrow.gif" width="320" alt="BoneMarrow">
</p>

# BoneMarrow

**Boot straight into a language model.** BoneMarrow turns an old x86-64 machine into a local AI terminal. It boots from UEFI and runs inference on the CPU. No operating system, GPU or cloud service required.

**Run a model larger than your RAM.** BoneMarrow keeps the full model on NVMe. For each token, it loads only the experts it needs and reuses the ones already in memory. At boot, BoneMarrow sizes the cache to the RAM your firmware makes available. It can also stream shared weights when they don’t fit.

Got an old server or a retired workstation? Put it back to work. The tokens come slowly, but **slow is better than nothing** when you can run a 122-billion-parameter model on hardware you already own.

**BoneMarrow is in active development.** If you’re into x86 assembly, UEFI or NVMe streaming, [join us](https://github.com/lazyfao/bonemarrow/issues). Help us get the first word on screen sooner.

**What’s new: faster NVMe reads.** BoneMarrow now tests read modes at boot. On our dual Xeon, it picked 512 KiB reads and finished the same coding task in **98.72 seconds instead of 115.65**. [How the reader chooses](docs/PHYSICAL.md#how-reads-are-chosen) · [Benchmark](#bare-metal-benchmark)

## Get it running

**Boot from USB. Stream the model from NVMe.** For Qwen3.5-122B you’ll need:

- An x86-64 CPU with **AVX2, FMA, F16C and XSAVE**.
- 64-bit UEFI with a working watchdog, graphics at 1024×768 or higher and a keyboard that works in the firmware menu. The unsigned build requires Secure Boot off.
- A FAT32 USB stick and a spare NVMe SSD with **512-byte logical sectors**. Use an empty drive or an empty GPT partition, at least **77 GB** in size and visible to UEFI. Writing the model overwrites that target.

The model occupies 71.3 GiB on NVMe. You need room in RAM for conversation state and read buffers. More RAM keeps more weights close to the CPU. See [memory and processor limits](docs/PHYSICAL.md#memory-and-processors) before preparing a drive.

Check the CPU flags and sector size from Linux without writing anything. Look for `nvme` under `TRAN` and `512` under `LOG-SEC`:

```sh
LC_ALL=C lscpu | grep -E 'Architecture|Flags'
lsblk -d -o NAME,MODEL,SIZE,TRAN,LOG-SEC
```

<details>
<summary><strong>Build the boot files and model image</strong></summary>

On a Debian 13 build machine, allow **160 GB free** for the downloads and output. Install the [physical build dependencies](docs/PHYSICAL.md#1-build), then work from the source directory:

1. Save just `tokenizer.json` and `tokenizer_config.json` from [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) in `tokenizer/`. The models share a vocabulary. You don’t need the 2B weights.
2. Save all three [Unsloth 122B Q4_K_M shards](https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF/tree/51eab4d59d53f573fb9206cb3ce613f1d0aa392b/Q4_K_M) in `Q4_K_M/`. Don’t concatenate them. The importer rebuilds the header and verifies the weights.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B tools/tokenizer_prepare.py --source tokenizer --out build/codec
make physical122
python3 -B tools/model.py 122 Q4_K_M/*.gguf --out build/122.raw
```

Copy `BOOTX64.EFI` and `OFL.txt` from `build/physical122/` into `EFI/BOOT/` on the USB stick.

**Writing the raw image overwrites the selected drive or partition.** Never use your system disk. Back up your data elsewhere. Verify the drive serial number and partition, and confirm the target is unused. Follow [the physical installation guide](docs/PHYSICAL.md) to write `build/122.raw` directly to the start of that target and verify it by reading it back. Don’t copy it into a filesystem or accept a prompt to format it afterward.

</details>

**First boot:** choose the prepared USB stick in the one-time UEFI boot menu. Loading and verification can take several minutes. When you see **Ready**, type the [benchmark prompt](#bare-metal-benchmark) and press **Enter**. Then ask: `What does your function return for gcd(-54, 24)?` The answer should be `6`.

**Esc** stops a reply. `/clear` starts a fresh conversation. `/quit` returns to firmware.

## How it works

The engine is written in **C and x86-64 assembly**. Qwen3.5-122B is a *mixture of experts* model. Each of its 48 layers chooses **8 of 256 experts** per token. That’s 384 expert selections per token out of 12,288 possible experts.

When a selected expert is missing, the engine reads its three matrices from a raw NVMe image using UEFI Block I/O. It checks the weights against SHA-256 digests before using them. The engine locates each matrix by its byte offset, without a filesystem. Once the cache fills, the least recently used expert makes room for the next one.

UEFI MP Services lets the boot processor share matrix rows with the other available processors. The console shows how many logical CPUs computed rows for your request.

## Bare-metal benchmark

We typed the same prompt into three builds on a Lenovo server with two Xeon E5-2680 v4 processors, 64 GiB of RAM and a WD Blue SN5100 NVMe SSD. All ran Qwen3.5-122B-A10B `Q4_K_M` directly from UEFI. Both multicore builds used **all 56 hardware threads across 28 physical cores** for matrix work.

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

All three answers matched and passed **10/10 tests**, including negative inputs and `(0, 0)`.

| Same 40-token answer | Single CPU | Alpha 1 · 56 threads | New reader · 56 threads |
|---|---:|---:|---:|
| First code on screen | 355.10 s | 67.39 s | **56.09 s** |
| Complete answer | 648.07 s | 115.65 s | **98.72 s** |
| Decode | 0.13 tok/s | 0.80 tok/s | **0.91 tok/s** |
| Weight reads | 609 MiB/s | 764 MiB/s | **1,207 MiB/s** |

The new reader delivered weights **58% faster** and cut total response time by **14.6%** versus Alpha 1. One run per build, empty expert cache, startup excluded. The meter measures useful bytes during reads, not peak SSD bandwidth. See the [screens and test conditions](docs/PHYSICAL.md#tested-on-hardware).

[llm.asm](https://github.com/alesha-pro/llm.asm) inspired the bare-metal approach and contributed math and tokenizer routines. [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) inspired on-demand expert loading.

[License](LICENSE) · [Notices](NOTICE)
