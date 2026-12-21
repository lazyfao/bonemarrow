# Physical machine: 122B

**Installing Qwen3.8-Flash-Next?** Use the [Flash-Next instructions](FLASH_NEXT.md#build-without-writing-a-device). Both models use the hardware and Debian packages below, but Flash-Next has its own tokenizer, four-shard image and EFI build. The `122.raw` commands on this page are for Qwen3.5 only.

BoneMarrow runs as one x86-64 UEFI application. Firmware reads the drive, supplies graphics and keyboard input, and starts the other processors. Boot services stay active until BoneMarrow returns to firmware.

**Experimental.** The [hardware results](#tested-on-hardware) below cover one machine. Check the CPU counter during your first request to see how many processors actually took part.

## What you need

| | |
|---|---|
| Firmware | 64-bit UEFI with Secure Boot off (the image is unsigned) and a working watchdog timer |
| CPU | AVX2, FMA, F16C and XSAVE. Parallel execution uses UEFI MP Services. |
| Memory | Room for the workspace, cancellation checkpoint, read buffers and firmware. [Details below](#memory-and-processors). |
| Model drive | an NVMe drive with **512-byte logical sectors**, visible to firmware as NVMe: not behind RAID or VMD mode, USB or SATA |
| Display and keys | firmware graphics of at least 1024×768 and a keyboard the firmware setup screens accept |
| Boot medium | a separate FAT-formatted USB stick |

## 1. Build

On a Debian 13 x86-64 build machine, install:

```sh
sudo apt install build-essential nasm gcc-mingw-w64-x86-64-posix binutils-mingw-w64-x86-64 \
  python3 python3-venv fonts-liberation libfreetype6 libcairo2
```

The build checks the exact Liberation 2.1.5 font files. The optional emulator tests also need `qemu-system-x86` and `ovmf`. From the source root, follow [section 2 of the build guide](RUN.md#2-build-the-chat-image) through the `tokenizer_prepare.py` command. Instead of `make chat35` or `make chat122`, build the physical application with:

```sh
make physical122
```

The result is `build/physical122/BOOTX64.EFI` with `OFL.txt` next to it. It contains tokenizer data, layout and digests, but no weights. `make check-physical` runs the offline checks described below; `make check-physical122` also boots the built image under OVMF against empty stand-in drives.

## 2. Put the model on the drive

Use the three pinned shards and the `tools/model.py 122` command in [section 3 of the build guide](RUN.md#3-prepare-a-read-only-model-image). Skip `tools/chat.py`. The resulting `build/122.raw` is 76,536,964,608 bytes. There is no filesystem and no configuration. The image starts at **sector 0** of either

- a whole NVMe drive used for nothing else, or
- a **GPT partition** on an NVMe drive, at least as large as the image.

This repository has no tool that writes a drive. **Writing a raw image destroys what the target held.** Use a spare target. Verify the serial number, capacity and partition identity, and keep a tested off-drive backup of anything you need. Unmounting alone is not enough: check for swap, RAID, LVM, virtual machines and boot dependencies. Do not write to an active device or to the drive holding your only copy of the model. On Linux, for a partition:

```sh
target=/dev/disk/by-id/nvme-EXAMPLE-part1  # Replace with your verified spare partition
test -b "$target" &&
  sudo dd if=build/122.raw of="$target" bs=4M conv=nocreat,fsync status=progress &&
  sudo blockdev --flushbufs "$target" &&
  sudo cmp -n 76536964608 build/122.raw "$target" &&
  echo 'Readback matched'
```

Stop if you do not see `Readback matched`. The block-device check cannot tell whether you picked the right disk. After writing, decline any OS prompt to initialize or format this seemingly unused storage. This is not a secure erase: old bytes beyond the image may remain.

Firmware must expose the partition as a Block I/O device. Use an ordinary data partition, without the no-block-I/O flag. If your firmware skips unlisted devices, ensure the model drive is visible in the boot menu. A partition on an MBR-partitioned drive is not accepted.

## 3. Boot

Copy `build/physical122/BOOTX64.EFI` to a FAT-formatted USB stick as `EFI/BOOT/BOOTX64.EFI`, place `OFL.txt` beside it, and choose that stick in the firmware boot menu.

The program looks at every drive firmware lists. It reads **one sector** from each NVMe namespace or GPT partition that has 512-byte sectors and room for the image, and nothing at all from any other medium. Exactly one must start with the 122B header. No drive, or more than one, ends the session with a message. Remove or detach the extra copy.

Then it checks the processors, sizes the cache and verifies all 6.0 GiB of shared weights. This can take minutes. **Ready** appears when the check has passed. From there the console works as in [Build and run](RUN.md), section 4, with the same 2,048-position conversation and 512 selections per reply. The first request starts with an empty expert cache. Each cache miss reads and verifies all three matrices of the selected expert. A full cache evicts the least recently used expert. `/clear` keeps the cache.

The picture is 1024×768, centred if the firmware mode is larger. If the current mode is smaller, the smallest sufficient mode is selected and the previous one restored at exit.

## Memory and processors

The top line of meters reports what happened on this boot.

- **RAM** shows allocated model, buffer and transcript pages over available MiB. The denominator counts conventional memory in the UEFI memory map after display setup, processor scratch and the transfer window. The numerator includes the transfer window. Neither number is the installed DIMM capacity.
- **Cache** shows occupied slots over allocated slots. One slot holds one expert. **Hits** is the fraction of expert requests served from RAM since boot.
- **Row CPUs** shows the number of distinct logical processors that completed matrix rows for this request over the number firmware reports enabled. It begins at zero. With multiple participants the label changes to **CPUs async** for a team serving the whole reply or **CPUs sync** for separate blocking calls. A question mark means MP Services was unavailable and only the boot processor can work. This measures participation, not simultaneous occupancy or speedup.
- **NVMe weights** counts expert reads and any rereads of shared weights this turn. The rate uses time spent reading those bytes through firmware. It excludes cache hits, startup and sector padding.

BoneMarrow leaves a 64 MiB margin in the conventional memory budget. It allocates the model workspace and cancellation checkpoint separately, each needing a contiguous range of about 200 MiB. It also needs the transcript, a two-part staging buffer of about 10 MiB and at least one 5.44 MiB expert slot. The transfer window requests 1 MiB below 4 GiB. If only 128 KiB can be reserved there, the reader stays in the original 128K mode. A shortage or severe fragmentation can still prevent startup.

The allocator tries smaller requests when large ones fail. It packs the smallest shared spans first into up to 64 extents and uses remaining space for whole expert slots across up to 640 parts. Enough RAM can hold all 12,288 experts. Slots fill on demand. A machine with little memory may need repeated reads for almost every matrix.

For each shared span that cannot stay in RAM, startup computes both the original span digest and a SHA-256 digest per 1 MiB chunk. The original digest chain must match the compiled reference before any use. Later requests read and check the complete chunks they touch. Two separate buffers keep both gate and up matrices valid until all their rows finish.

At startup the boot processor checks each enabled processor’s health and vector support through MP Services. With a unique table matching the boot CPU, workers look up their hardware ID in it rather than calling firmware concurrently. Otherwise they use the firmware handle. CPU startup errors include counts (reported enabled / enabled flags seen / healthy seen / boot CPU flags, capped at 9999). Healthy, compatible processors divide large quantized matrices into disjoint row ranges and also help verify weights. Each uses private scratch and vector state. The order of arithmetic within a row, expert selection and accumulation stays the same.

On the RD450X, **none** of the 56 enabled processors had the firmware health bit set, including the working boot processor. Only if that indication is uniformly absent does BoneMarrow consider every enabled CPU for a direct test. Each worker must support the vector instructions, compute an exact known Q8 row and restore CPU state. A failed restoration stops startup. Disabled processors and individual health exclusions stay excluded. This is a compatibility decision, not hardware health certification. Startup checks do not count towards the Row CPUs meter.

When firmware accepts nonblocking `StartupAllAPs`, one team serves the reply and returns before the next edit. If firmware refuses nonblocking dispatch after ReadyToBoot, the boot processor computes its range first, then dispatches the other ranges together with a blocking call. This adds firmware overhead, especially on small matrices. The engine waits for every range before reusing weights or output. Cancellation and errors also drain the team before returning any pages.

## How reads are chosen

Before the first question, **Boot MiB/s** compares reads of the same 16 MiB of shared weights into an empty cache slot. The highlighted mode is used for the session. These are short setup samples, not sustained bandwidth or inference measurements. The per-turn NVMe meter replaces them after Enter.

- **128K** and **512K**: synchronous firmware calls of up to 128 or 512 KiB, then a copy from low memory.
- **Q2**: up to two 512 KiB requests in flight through Block I/O 2 on the selected drive. Firmware may still serialize them. The next read can run while we copy the previous one.
- **Direct** and **Direct Q2**: 512 KiB synchronous or queued requests with aligned whole sectors read into the final destination where possible. Edges still use a private window. Firmware may copy internally. This is not native controller ownership.

Each of eight 2 MiB samples is read first with the original path as a byte reference, then once per available mode, reversing order on alternate samples. Comparisons are outside timing. A mode must reduce accumulated time by more than 5% to replace the running choice. `--` means no usable rate. The samples are discarded, not credited as model reads. Only a capability refusal during probing can exclude a path. Media changes, device errors, mismatched bytes or failed completions stop the session; model reads never retry. All queued work drains on error before buffers are released. The usual digests still gate every weight.

## How it ends

- **`/quit`** returns to firmware with `BoneMarrow session ended.`
- **Fifteen minutes without a key** at the editor does the same with `BoneMarrow closed: no key for a while.` A reply in progress is never cut off by this. Press Esc to stop one.
- **A failed check** shows the reason and firmware status code for 20 seconds. With working graphics, the first 15 seconds are on the BoneMarrow screen and the last five on the restored firmware console. Otherwise the message goes to the firmware console alone. Reasons include an unsupported CPU, no usable display, no matching drive, too little memory, a drive error, a changed medium and weights that do not match the pinned digests.
- **A hang** is left to firmware: the program arms the standard watchdog for five minutes and re-arms it between steps. It never disables it, and it refuses to run if firmware will not arm it.

What firmware does next is its own choice: the next boot entry, its menu or a shell.

## What it does and does not touch

- **Drives are only read.** For data transfer the program calls only `ReadBlocks` or `ReadBlocksEx`: no write, flush, reset or controller command. Nothing is saved anywhere, including the conversation.
- **Weights are verified before use.** The shared weights as a whole at startup, each expert when loaded, against digests compiled into the image. The header test only chooses the drive.
- **Memory is returned.** Before exit the transfer buffer, model workspace, transcript and prompt tokens are zeroed and the picture is painted over. This is not secure erasure: the last line typed and the public weights stay in memory that firmware may reuse.
- **Vector controls and x87/SSE state are restored.** Upper YMM halves are volatile under the firmware ABI. Arithmetic runs with interrupts held and AVX state enabled, and the firmware's control registers are put back and compared before any firmware call. A mismatch ends the session.

## Limits

- This profile supports the pinned 122B model. The UEFI memory map must fit in 128 KiB. The firmware watchdog remains armed while waiting for workers, including if firmware fails to signal completion.
- 4096-byte-sector drives, MBR partitions and drives firmware does not present as NVMe are ignored.
- US keyboard layout. Ctrl+W depends on the firmware reporting it. Rates on screen use a time-stamp counter calibrated against a firmware delay and are approximate.
- Firmware that reports AVX2 but mishandles saved vector state, or whose drive or display services misbehave, is outside what offline tests can show.

## What the tests cover

`make check-physical` needs no model, drive or codec.

- **Fake firmware on the host** (`tests/physical_host.c`): the real drive selection, staged reads, expert cache, editor, chooser and conversation loop with synthetic model steps. It checks that unsupported media are never read, that seven-segment expert digests computed independently are accepted and a flipped bit refused, and that every way out returns all memory, restores the display mode and leaves the watchdog armed.
- **Memory and streaming** use simulated firmware maps, including 640 MiB, fragmented 24 GiB, 64 GiB and 96 GiB. Large allocations use sparse address space with synthetic steps. Separate tests read actual synthetic spans, check their digest chain against Python hashlib, hold two unaligned matrices and reject a modified chunk on reread.
- **Parallel arithmetic** uses concurrent host threads, including 56 with a nonzero boot handle, odd counts, a single CPU, disabled and incompatible processors, blocking dispatch and startup, worker and join faults. Independent kernel counters check row participation and byte comparisons cover Q4, Q5, Q6 and Q8.
- **Frame identity**: the stops, chat template and marker check are textually the same as in the virtual machine's loop.
- **Queue tests** use delayed, reverse-order completions, failed waits, partial admission, unaligned and tail reads, corrupt data, resource refusal and a separate synthetic NVMe boot with 128 KiB MDTS.
- **OVMF in QEMU** exercises three firmware processors with the real vector adapter and compares Q8 and grouped Q4 rows against serial output. It also tests the editor through real firmware graphics and keys with a scripted answer, `/quit` and the idle return.

`make check-physical122` adds: the built image under OVMF refuses a missing drive, SATA, 4096-byte, short and other-model drives and two candidates, and accepts one whole namespace or one GPT partition before stopping for lack of memory. None of these tests runs the model.

## Tested on hardware

### Adaptive NVMe reads

On 21 December 2026 the same Lenovo and raw model ran the ordinary `make physical122` build (EFI SHA-256 `27bb039abff642e37de0a201be314c30fd47aa8d9666891dee83bc1245aed588`). Boot samples measured 858 MiB/s at 128 KiB and 1,575 MiB/s at 512 KiB. Firmware produced no usable rate for the queued or direct modes on this machine. BoneMarrow chose synchronous 512 KiB reads through the low-memory buffer. No model conversion or drive rewrite was needed.

The two 56-thread builds each read 34.88 GiB for the [same request](../README.md#bare-metal-benchmark). Read time fell from 46.74 to 29.58 seconds, or 764 to 1,207 MiB/s. First code appeared after 56.09 seconds instead of 67.39. The new build finished in 98.72 seconds at a displayed 0.91 tokens/s during decode. The same 40-token function passed all ten cases unedited. These are separate cold-cache runs a day apart, not a comparison of every internal score or a guarantee on other firmware.

### Adaptive memory and 56 hardware threads

On 20 December 2026 we booted the ordinary `make physical122` application from USB on the same Lenovo RD450X as the single-core test below. The EFI binary had SHA-256 `d49e6e5a1635159386fc946c8eacb48ad92a1049a7fbdac2b36e635592248ae6`. The same verified raw 122B model was on the WD. Three earlier builds returned before the editor appeared. The third exposed the uniformly clear health flags described above. No question was submitted on those boots.

The console started at **0/56**. All **56/56 logical CPUs** completed matrix rows during the request, using the asynchronous team. The two sockets contain 28 physical cores in total. This counts distinct contributors, not how busy they were. The allocator used 65,273 of 65,339 MiB reported on screen, enough for all shared weights and 10,795 expert slots. Only 6,569 slots filled on this turn.

![The physical console after the 56-thread run](physical-56.png)

The same typed 34-position prompt produced the same visible 40-token function. It passed all ten cases without edits. **67.39 s** to first code, **115.65 s** total, **0.80 tokens/s** displayed decode. An external observer measured **116.22 s** from sending Enter to seeing Ready. The display reported 76% cache hits and 34.88 GiB read in 46.74 s of I/O (764 MiB/s). `/quit` returned to the normal boot path.

This compares two complete builds, one successful run each, not processor counts in isolation. The larger cache saved just six expert loads for this request. Neither screen records every score or expert ID. Low-memory checks used synthetic data, not a second physical machine.

### Earlier single-core build

On 20 December 2026, before adaptive memory and MP Services, we booted the ordinary `make physical122` image on a Lenovo RD450X with two Xeon E5-2680 v4 processors. One core ran inference. The USB stick supplied the EFI application. The WD Blue SN5100 supplied the raw model at sector zero. No hypervisor, filesystem on the model drive, private sector map or compiled-in question was involved.

The existing prepared model matched the [importer's](../tools/model.py) expected logical SHA-256 `5d2b7f3a566a1dab7d29eaf22026907cc5117ea8ab3a5d4c04c3532a36185867`. We verified the entire image and 320 bytes of zero padding by reading the WD back. We did not repeat the three-shard download and import. The EFI file built from the clean source had SHA-256 `935c5c7b40cd70acf40788d9106d4a1aa5f506cebf577e143ebac0c83694f7d6`.

![The first prompt in the editor, with the animated ASCII logo above it](physical-intro.png)

The remote management keyboard dropped and repeated characters during fast automated typing. We discarded the unsent draft, paced the input and checked it on screen before pressing Enter once. The intro stopped when the terminal accepted the message. We read the six visible lines back from the screen using the build's glyphs. The function passed ten signed, zero and ordinary cases without edits. `/quit` returned the machine to its normal boot path.

![Completed answer and live meters from the physical console](physical-answer.png)

For this one request with an empty expert cache, the prompt took 34 positions and the answer 40. First displayed token: **355.10 s**. Total: **648.07 s**, including the first-token wait. Decode: **0.13 tokens/s**. The 609 MiB/s meter covers useful expert bytes during read intervals, not the drive's peak. An external observer measured 648.64 s from sending Enter to seeing Ready again. Neither time includes loading or editing. This is a working interactive path, not evidence of comparable speeds on other machines or an independent check of every score.
