# Qwen3.8-Flash-Next on bare metal

[Build the image](#build-without-writing-a-device) · [Install and boot](#install-and-boot) · [First conversation](#first-conversation)

`make physical-next` builds a separate experimental UEFI application for the [Unsloth UD-Q4_K_XL files](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-Q4_K_XL). It does not change `make physical122` or accept arbitrary Qwen4 models. No weights ship here. Read the [Qwen Community License 1.0](../profiles/next/Qwen-LICENSE), including its commercial-use conditions, before downloading. Keep the notice with all copies. The EFI also embeds it.

## Tested on hardware

On 21 December 2026 we booted from USB on a Lenovo RD450X with two Xeon E5-2680 v4 CPUs, 64 GiB RAM and a WD Blue SN5100. The raw image was **103.69 GiB**. The engine allocated 65,265 of 65,331 MiB available at boot, including 15,667 expert slots. All 56 logical processors completed matrix rows. The reader chose synchronous 512 KiB transfers. The **async** label on screen refers to CPU workers, not disk reads.

The [same coding request](../README.md#bare-metal-benchmark) took 34 input positions. The first token appeared 42.26 seconds after Enter. The 38-token reply finished in 73.62 seconds, including 21.57 seconds reading 24.11 GiB. The displayed function passed ten cases against Python’s `math.gcd` without edits.

![Flash-Next’s GCD function and first-turn meters on the Lenovo](flash-next.png)

We then asked `What does your function return for gcd(-54, 24)?` without clearing. The answer was `6` in 21.45 seconds, with 5.06 GiB read. That’s one output token, so the console shows no decode rate. [Follow-up screen](flash-follow.png)

These are two turns in one session. A separate CPU check compared the first two input positions with an independent scalar implementation using binary16 KV. All 960 ranked expert IDs matched; the largest absolute difference across 496,640 output scores was about 0.00000382. This does not establish numerical agreement across the full conversation.

## What runs

* One text sequence, 2,048 positions maximum. For the pinned QSA configuration the 2,048-key budget covers all complete four-token groups and the tail is always included. For `n` visible keys the set is `0 .. 4*floor(n/4)-1` plus the remaining `n%4` keys. At this length the indexer cannot exclude a causal key. Its weights are verified but its ranking is not computed. **Do not increase the context define**: the full-attention path would need to implement sparse selection. No vision, packed sequences or speculative decoding.
* Four residual streams, separate attention and FFN mixers per layer, one final mixer, 36 recurrent layers and 12 grouped-query attention layers. GGUF's V heads are already tiled and the relevant normalization offsets folded. The linear gate uses sigmoid. Float arithmetic with binary16 KV storage; not BF16-equivalent execution.
* 10 routed experts of 512 per layer plus the shared path. One cache slot holds one expert's complete gate, up and down matrices. Boot sizes the cache after reserving working memory and placing fixed weights. See [physical setup](PHYSICAL.md) for CPU, firmware and console requirements. The number of slots is machine-specific.
* At the second layer, 16 deterministic n-gram lookups per position fetch 90 bytes each from a 28,800,138,240-byte IQ4_NL table. The reader verifies whole 128 KiB blocks, including both blocks of a split row. The weight meter includes those block reads and any streamed fixed weights, not just routed experts. Per-turn time excludes initial loading. An expert cache hit does not imply that the entire turn ran from RAM.
* Greedy, nonthinking text framing. Chat may stop on 248046 or 248044. The n-gram boundary is 248044 only. The input path is the compact ASCII editor; the GGUF codec does not normalize decomposed Unicode to NFC. Up to 128 selections per reply including stop; `/clear` resets conversation state but retains verified weights. `/quit` returns to firmware.

## Build without writing a device

Use the `main` branch. Check the [hardware requirements](PHYSICAL.md#what-you-need) and install the [Debian 13 packages](PHYSICAL.md#1-build), then return here **before** the Qwen3.5 tokenizer step. Allow at least **112 GB on a spare NVMe target** and about **225 GB of separate working space** for the downloads and raw image. Use a local filesystem that supports large files and hard links, such as ext4.

After reviewing the [model license](../profiles/next/Qwen-LICENSE), download all four [UD-Q4_K_XL shards](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-Q4_K_XL) into `UD-Q4_K_XL/` in the source directory. Keep their original filenames. The small first shard contains the tokenizer. No Qwen3.5 files are needed.

Run this block in Bash from a fresh checkout. It creates a new **regular file**, not a merged GGUF. Each shard keeps its own header and ends with zero padding to a 4,096-byte boundary. Do not use the 122B importer. The example refuses to overwrite an existing image. If interrupted, don’t use the partial output.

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

The image occupies **111,334,662,144 bytes**. Check the four printed `sha256` values against the pinned files on Hugging Face. The build checks the manifest digest before linking.

**Rebuilding?** The recipe requires fresh paths for `build/next-codec/`, `build/next.raw` and `build/next-input/manifest.bin`. If the codec and manifest are already verified, run only `make physical-next`. If you already have a verified image, skip the Python assembly block and use its path with `--image`. To build from the downloads alone, replace `--image build/next.raw` with `--shards "$@"` inside the recipe; that produces the manifest, **not** the raw image.

## Install and boot

**Writing the image destroys data on the selected target.** Use only an empty, unused NVMe drive or GPT partition with 512-byte logical sectors that UEFI can see. Never use your system disk, your only copy of the model or a target containing Qwen3.5. Keep a tested backup on another drive. Check the serial number, partition, capacity in bytes and mount points:

```sh
lsblk -b -o NAME,MODEL,SERIAL,SIZE,TRAN,LOG-SEC,MOUNTPOINTS
```

Unmounting alone is not enough. Check for swap, RAID, LVM, boot and other dependencies. If unsure, stop. For a **fresh, zero-offset installation**, replace the example with the stable path of your verified spare partition. The checks below cannot tell whether you chose the right device.

```sh
target=/dev/disk/by-id/nvme-EXAMPLE-part1
test -b "$target" &&
  test "$(stat -c %s build/next.raw)" = 111334662144 &&
  test "$(sudo blockdev --getss "$target")" = 512 &&
  test "$(sudo blockdev --getsize64 "$target")" -ge 111334662144 &&
  sudo dd if=build/next.raw of="$target" bs=4M conv=nocreat,fsync status=progress &&
  sudo blockdev --flushbufs "$target" &&
  sudo cmp -n 111334662144 build/next.raw "$target" &&
  echo 'Readback matched'
```

Stop unless you see `Readback matched`. Decline any prompt to initialize or format the model drive. The EFI application expects exactly one matching target.

Copy `build/physical-next/BOOTX64.EFI` and its adjacent `OFL.txt` to `EFI/BOOT/` on a separate FAT32 USB stick. Include `profiles/next/Qwen-LICENSE`. If the stick already boots Qwen3.5, keep its original executable and name the new one `NEXT.EFI` instead. Use the one-time UEFI boot menu or select `NEXT.EFI` from the firmware file browser. Wait for **Ready** before typing. The build selects the model; there is no in-session switch.

**Reproducing the test layout:** the Lenovo already had a 122B image at zero. We placed the new image at an offset of 80 GiB and built with `make physical-next BASE_BYTES=85899345920` (EFI SHA-256 `97c4c8c56de53006dc22ade64270d8fde95387331c39f3f344452ce94570be73`). This is not a required offset. The default build reads from byte zero of the target. The test used a verified raw image, not the regular-file assembly example above.

## First conversation

At **Ready**, check the console says `Qwen3.8 / Flash-Next`. Type `Python: implement gcd(a,b) with Euclid for signed integers and zeros. Only code, no fences.` Press **Enter**. Without clearing, ask `What does your function return for gcd(-54, 24)?` The expected answer is `6`.

**Esc** stops a reply. `/clear` starts a new conversation without emptying the expert cache. `/quit` returns to firmware. This build allows 2,048 positions for the conversation and 128 selections per reply, including the stop token.

## Checks

```
. .venv/bin/activate
python3 -B tests/next_math.py
python3 -B tests/next_reference_test.py
python3 -B tests/next_storage.py
python3 -B tests/next_codec.py --source build/next-input --codec build/next-codec --out build/next-check
```

Run these after preparing the codec and `build/next-input` as above. The first three use synthetic data. Install `qemu-system-x86` and `ovmf` and use a sparse-capable filesystem for the firmware storage tests. For the optional decoder comparison put ggml's `ggml-common.h` and `ggml-quants.c` in `build/next-input` first (trusted sources only: the test compiles extracted functions). The codec test needs `tokenizer.json`, `chat_template.jinja` and `generation_config.json` from [Qwen's pinned release](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) in `build/next-input/`; install Jinja2 to exercise template rendering. The independent CPU comparison uses the scalar program in `tests/next_reference.c` with `NX_HALF_KV`, not a cloud model or an official BF16 reference.
