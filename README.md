<p align="center">
  <img src="https://raw.githubusercontent.com/lazyfao/bonemarrow/ascii/assets/bonemarrow.gif" width="320" alt="BoneMarrow">
</p>

# BoneMarrow

**Boot straight into a language model.** BoneMarrow turns an old x86-64 machine into a local AI terminal. It boots from UEFI and runs inference on the CPU. No operating system, GPU or cloud service required.

**Run a model larger than your RAM.** BoneMarrow keeps the full model on NVMe. For each token, it loads only the experts it needs and reuses the ones already in memory. At boot, BoneMarrow sizes the cache to the RAM your firmware makes available. It can also stream shared weights when they don’t fit.

Got an old server or a retired workstation? Put it back to work. The tokens come slowly, but **slow is better than nothing** when you can run a 122-billion-parameter model on hardware you already own.

**BoneMarrow is in active development.** If you’re into x86 assembly, UEFI or NVMe streaming, [join us](https://github.com/lazyfao/bonemarrow/issues). Help us get the first word on screen sooner.

**What’s new: [Qwen3.8-Flash-Next](docs/FLASH_NEXT.md).** We ran **103.69 GiB of weights on a 64 GiB server**. The larger model read less from NVMe and finished the coding task in **73.62 seconds**, down from 98.72 with Qwen3.5-122B. [Compare the two runs](#bare-metal-benchmark).

Already running Qwen3.5? Keep your model drive and build commands. Flash-Next is a separate, opt-in EFI build. Both builds [choose a read mode at boot](docs/PHYSICAL.md#how-reads-are-chosen).

## Get it running

**Boot from USB. Stream the model from NVMe.** Choose one physical build:

| Model | Raw image | Build | Setup |
|---|---:|---|---|
| Qwen3.5-122B-A10B · `Q4_K_M` | 71.28 GiB | `make physical122` | [122B guide](docs/PHYSICAL.md) or steps below |
| Qwen3.8-Flash-Next · `UD-Q4_K_XL` | 103.69 GiB | `make physical-next` | [Flash-Next guide](docs/FLASH_NEXT.md) · [Qwen Community License](profiles/next/Qwen-LICENSE) |

**For Flash-Next, follow its own guide.** It uses four separately aligned shards, not the 122B importer. Writing either image over the other will destroy the existing model.

For Qwen3.5-122B you’ll need:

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
<summary><strong>Build the Qwen3.5-122B boot files and model image</strong></summary>

On a Debian 13 build machine, allow **160 GB free** for the downloads and output. Install the [physical build dependencies](docs/PHYSICAL.md#1-build), then work from the source directory:

1. Save just `tokenizer.json` and `tokenizer_config.json` from [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) in `tokenizer/`. The Qwen3.5 models share a vocabulary. You don’t need the 2B weights.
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

Flash-Next chooses **10 of 512** per layer, but each expert is smaller. It also has a **26.82 GiB** table for pairs and triples of tokens. BoneMarrow leaves that table on NVMe and looks up just 16 rows per token, reading and verifying the blocks that contain them.

When a selected expert is missing, the engine reads its three matrices from a raw NVMe image using UEFI Block I/O. It checks the weights against SHA-256 digests before using them. The engine locates each matrix by its byte offset, without a filesystem. Once the cache fills, the least recently used expert makes room for the next one.

UEFI MP Services lets the boot processor share matrix rows with the other available processors. The console shows how many logical CPUs computed rows for your request.

## Bare-metal benchmark

We typed the same prompt on a Lenovo RD450X with two Xeon E5-2680 v4 processors, 64 GiB of RAM and a WD Blue SN5100 NVMe SSD. Both models ran directly from UEFI. All **56 hardware threads across 28 physical cores** computed matrix rows.

> Python: implement gcd(a,b) with Euclid for signed integers and zeros. Only code, no fences.

| First request, empty expert cache | Qwen3.5-122B | Qwen3.8-Flash-Next |
|---|---:|---:|
| First code on screen | 56.09 s | **42.26 s** |
| Complete reply | 98.72 s | **73.62 s** |
| Decode rate | 0.91 tok/s | **1.18 tok/s** |
| Weight data read | 34.88 GiB | 24.11 GiB |
| Time in reads | 29.58 s | 21.57 s |
| Effective read speed | 1,207 MiB/s | 1,144 MiB/s |
| Output tokens before stop | 40 | 38 |

Flash-Next read **31% fewer bytes** and finished **25.10 seconds sooner** despite the lower read rate. Both functions passed **10/10 tests** without edits. Asked what its function returns for `gcd(-54, 24)`, Flash-Next answered `6` in 21.45 seconds. [See the console and follow-up](docs/FLASH_NEXT.md#tested-on-hardware).

One run per build, timed from Enter, excluding startup. The models, quantizations and answer lengths differ. This compares two runs, not an engine speedup on identical weights.

### How the 122B build improved

We also ran **the same Qwen3.5-122B weights** on three versions of BoneMarrow. All three produced this function:

```python
def gcd(a, b):
    a = abs(a)
    b = abs(b)
    while b:
        a, b = b, a % b
    return a
```

It passed all ten cases, including negative inputs and `(0, 0)`.

| Same 40-token answer | Single CPU | Alpha 1 · 56 threads | New reader · 56 threads |
|---|---:|---:|---:|
| First code on screen | 355.10 s | 67.39 s | **56.09 s** |
| Complete answer | 648.07 s | 115.65 s | **98.72 s** |
| Decode | 0.13 tok/s | 0.80 tok/s | **0.91 tok/s** |
| Weight reads | 609 MiB/s | 764 MiB/s | **1,207 MiB/s** |

The new reader delivered weights **58% faster** and cut total response time by **14.6%** versus Alpha 1. One run per build, empty expert cache, startup excluded. The meter measures useful bytes during reads, not peak SSD bandwidth. See the [screens and test conditions](docs/PHYSICAL.md#tested-on-hardware).

[llm.asm](https://github.com/alesha-pro/llm.asm) inspired the bare-metal approach and contributed math and tokenizer routines. [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) inspired on-demand expert loading.

[License](LICENSE) · [Notices](NOTICE)
