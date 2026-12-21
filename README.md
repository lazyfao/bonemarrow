<p align="center">
  <img src="https://raw.githubusercontent.com/lazyfao/bonemarrow/ascii/assets/bonemarrow.gif" width="320" alt="BoneMarrow">
</p>

# BoneMarrow

**Boot straight into a language model.** BoneMarrow turns an old x86-64 machine into a local AI terminal. It boots from UEFI and runs inference on the CPU. No operating system, GPU or cloud service required.

**[Watch BoneMarrow run Qwen3.5-122B on two old Xeons with 64 GiB of RAM](https://www.youtube.com/watch?v=-ASVZX6KGso)** · Screen recording on YouTube

**Run a model larger than your RAM.** BoneMarrow keeps the full model on NVMe. For each token, it loads only the experts it needs and reuses the ones already in memory. At boot, BoneMarrow sizes the cache to the RAM your firmware makes available. It can also stream shared weights when they don’t fit.

Got an old server or a retired workstation? Put it back to work. The tokens come slowly, but **slow is better than nothing** when you can run a 122-billion-parameter model on hardware you already own.

**BoneMarrow is in active development.** If you’re into x86 assembly, UEFI or NVMe streaming, [join us](https://github.com/lazyfao/bonemarrow/issues). Help us get the first word on screen sooner.

**What’s new: [Qwen3.8-Flash-Next](docs/FLASH_NEXT.md).** We ran **103.69 GiB of weights on a 64 GiB server**. The larger model read less from NVMe and finished the [coding task](#bare-metal-benchmark) in **73.62 seconds** versus 98.72 for Qwen3.5-122B.

Already running Qwen3.5? Keep your model drive and build commands. Flash-Next is a separate, opt-in EFI build. Both builds [choose a read mode at boot](docs/PHYSICAL.md#how-reads-are-chosen).

## Get it running

**Boot from USB. Stream the model from NVMe.** Start with [the source on `main`](https://github.com/lazyfao/bonemarrow/tree/main) and choose one build. The EFI file you boot selects the model.

| Model and setup guide | Quantization | Raw image | Build |
|---|---|---:|---|
| [Qwen3.5-122B-A10B](docs/PHYSICAL.md) | `Q4_K_M` | 71.28 GiB | `make physical122` |
| [Qwen3.8-Flash-Next](docs/FLASH_NEXT.md) | `UD-Q4_K_XL` | 103.69 GiB | `make physical-next` |

For either model you’ll need:

- An x86-64 CPU with **AVX2, FMA, F16C and XSAVE**.
- 64-bit UEFI with a working watchdog, graphics at 1024×768 or higher and a keyboard that works in the firmware menu. The unsigned build requires Secure Boot off.
- A FAT32 USB stick and a spare NVMe SSD with **512-byte logical sectors**. Use an empty drive or an empty GPT partition visible to UEFI: at least **77 GB for Qwen3.5** or **112 GB for Flash-Next**.

**Writing a raw image overwrites the target.** Never use your system disk. To keep an existing model, use a separate empty target. RAM must fit the working state and buffers. BoneMarrow uses the remaining space to cache weights.

Check the CPU flags and sector size from Linux without writing anything. Look for `nvme` under `TRAN` and `512` under `LOG-SEC`:

```sh
LC_ALL=C lscpu | grep -E 'Architecture|Flags'
lsblk -d -o NAME,MODEL,SIZE,TRAN,LOG-SEC
```

Install the [Debian 13 build dependencies](docs/PHYSICAL.md#1-build), then return here. Expand **one** recipe below and run it from the source directory. Stop on any error.

<details>
<summary><strong>Build the Qwen3.5-122B boot files and model image</strong></summary>

Allow **160 GB free** for the downloads and output. See [Qwen3.5 memory and processor limits](docs/PHYSICAL.md#memory-and-processors).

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

<details>
<summary><strong>Build the Qwen3.8-Flash-Next boot files and model image</strong></summary>

Read the [Qwen Community License 1.0](profiles/next/Qwen-LICENSE) before downloading. Allow **225 GB free** on the build machine for the downloads and image. Use a filesystem such as ext4 that supports large files and hard links.

Download all four numbered [Unsloth UD-Q4_K_XL shards](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-Q4_K_XL) into `UD-Q4_K_XL/`. Keep the original filenames. **Shard 1 contains the tokenizer.** Skip the Qwen3.5 downloads and importer.

Run this in Bash from a fresh checkout. Each shard keeps its header and gets its own zero padding to a 4 KiB boundary. Simply joining the files won’t work. **Build the EFI last:** it embeds the tokenizer and the verification manifest generated from the image.

```bash
(
set -e
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
SHARDS=UD-Q4_K_XL
set -- "$SHARDS"/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000[1234]-of-00004.gguf
mkdir -p build/next-input
cp profiles/next/* build/next-input/
cp "$1" build/next-input/shard1.header
python3 -B tools/next_codec.py --source build/next-input --out build/next-codec
python3 - "$@" <<'PY'
import shutil, sys
from pathlib import Path
parts = list(map(Path, sys.argv[1:]))
if [p.stat().st_size for p in parts] != [10946618, 49720539552, 32803030176, 28800138432]:
    sys.exit('Check the four shard filenames, order and sizes')
with open('build/next.raw', 'xb') as out:
    for p in parts:
        with p.open('rb') as src:
            shutil.copyfileobj(src, out, 8 << 20)
        out.write(bytes(-out.tell() % 4096))
PY
python3 -B tools/next_storage.py --headers build/next-input --image build/next.raw --out build/next-input/manifest.bin
make physical-next
)
```

Check the four printed shard hashes against the pinned downloads. `build/next.raw` must be **111,334,662,144 bytes**. Never install a partial image. If you’re rebuilding only the EFI, reuse the verified inputs and run just `make physical-next`.

- **NVMe:** follow [Flash-Next installation and readback](docs/FLASH_NEXT.md#install-and-boot) to write `build/next.raw` at byte **zero** of the empty target. Don’t use the 122B write command or the benchmark machine’s offset.
- **USB:** copy `BOOTX64.EFI` and `OFL.txt` from `build/physical-next/` plus `profiles/next/Qwen-LICENSE` into `EFI/BOOT/`. To keep an existing Qwen3.5 boot file, name the new executable `NEXT.EFI` and select it in the UEFI file browser.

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
