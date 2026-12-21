# Build and run

**Booting a physical machine?** Follow [Qwen3.8-Flash-Next](FLASH_NEXT.md#build-without-writing-a-device) or [Qwen3.5-122B](PHYSICAL.md). Flash-Next is a physical UEFI build only. It does not use the Qwen3.5 importer or launchers below.

This guide covers the **Qwen3.5 35B and 122B virtual builds**. Use a disposable VM on an x86-64 Linux host. The launchers never write a disk device. Use ordinary local files, not a physical drive, passthrough, a shared VM disk or a partition. Do not put a BoneMarrow VM image on a USB stick or your system boot volume.

## 1. Preview first

The reference build host is Debian 13, Python 3.13, NASM 2.16.03, GCC and MinGW-w64 GCC 14.2 (POSIX variant), cross-binutils 2.44, QEMU 10.0.13 and OVMF 2025.02. Run from the source root.

```sh
sudo apt install build-essential nasm gcc-mingw-w64-x86-64-posix binutils-mingw-w64-x86-64 \
  python3 python3-venv qemu-system-x86 qemu-system-gui ovmf fonts-liberation libfreetype6 libcairo2
make test
make run
```

Only package installation needs administrator access. `make test` uses headless QEMU and exercises native AVX2/FMA/F16C math on the host. `make run` needs a desktop display. The font builder checks the exact Debian Liberation 2.1.5 faces. Firmware paths are `/usr/share/OVMF/OVMF_CODE_4M.fd` and `OVMF_VARS_4M.fd` in the same directory. The latter is copied to a temporary directory. Use a temporary directory path without commas.

The preview does no inference. To run a model, you also need `/dev/kvm` access, an AVX2/FMA/F16C processor with XSAVE, eight vCPUs and **more free host memory than the guest allocation**. Allow for QEMU and other host services. The launcher does not check your available RAM. Do not overcommit a busy host.

## 2. Build the chat image

For **either** model, get only `tokenizer.json` and `tokenizer_config.json` from [Qwen/Qwen3.5-2B at the pinned revision](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc). Save the original files together, not the HTML pages or Git LFS pointers. No 2B weights are required. This source supplies the shared vocabulary and merges. The builder checks [both files and the reconstructed tables](../models/qwen35-tokenizer.json), and the final codec has a separate digest check.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B tools/tokenizer_prepare.py --source /path/to/tokenizer-files --out build/codec
make chat35     # or: make chat122
```

Run the tokenizer step once. It requires a fresh output directory. `make check-chat` is an alternative to the last line that builds both images and runs host-side checks. Neither command downloads weights. Each build uses the matching tensor directory and extent checksums under `profiles/`. These are metadata, not a weight conversion. The EFI files in `build/35/` and `build/122/` contain tokenizer data. Keep the adjacent `OFL.txt` and the upstream notices; this distribution is source-only.

## 3. Prepare a read-only model image

Choose **one** procedure. Use the pinned files; another conversion with the same advertised bit width is not interchangeable. Read the model terms before downloading. Use a local filesystem that supports hard links and large files, such as ext4. The output must be a **new filename**. Keep room for the inputs **and** the output: approximately 44.1 GB for 35B or 153.1 GB for 122B, plus free space for builds and the host. Do not modify files during import or use.

### 35B · 8 GiB guest

Get `Qwen3.5-35B-A3B-Q4_K_M.gguf` from [Unsloth's 35B repository](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/tree/bc014a17be43adabd7066b7a86075ff935c6a4e2).

```sh
python3 -B tools/model.py 35 /path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf --out build/35.raw
python3 -B tools/chat.py 35 build/35.raw
```

### 122B · 44 GiB guest

Get the three numbered GGUF files in [Unsloth's pinned Q4_K_M directory](https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF/tree/51eab4d59d53f573fb9206cb3ce613f1d0aa392b/Q4_K_M). Put only those three files in a directory. The glob below must expand in order 00001, 00002, 00003. The first file is metadata. The importer constructs the merged header and copies the two tensor payloads unchanged. Simply concatenating the three files will not work.

```sh
python3 -B tools/model.py 122 /path/to/Q4_K_M/*.gguf --out build/122.raw
python3 -B tools/chat.py 122 build/122.raw
```

The importer checks input sizes, complete SHA-256 digests and the logical output digest, then pads to a whole number of 512-byte sectors. It publishes the file only after the checks. Expected sizes: **22,016,023,552** or **76,536,964,608** bytes. The launcher checks file type and size, not the entire digest again; the guest checks fixed weights at startup and expert data on each miss. The profile has no guest network, monitor or personal diagnostic log. Host administrators can still see the console and memory.

## 4. At the keyboard

Wait for **Ready** and the Qwen model name. Use a US keyboard. Type a short line (up to 256 ASCII bytes) and press Enter. The editor supports arrows, Home, End, Backspace, Delete and Ctrl+W. Tab inserts an example you can edit. F1 opens help, PgUp/PgDn scroll, Esc discards a draft, cancels a prompt or stops a reply after the current token. Non-ASCII output may appear as `?`.

`/clear` resets conversation state without reloading. It is not secure erasure. `/quit` ends the guest. Closing a window is not a clean shutdown test. Model output is text: review it before running any code yourself.

The virtual profile uses Q35, standard VGA at 02.0, PS/2, one read-only NVMe namespace at 05.0, xAPIC, 1 GiB pages off and QEMU's exit device at 0xf4. Unsupported CPUs, firmware mappings or devices can fail before the first frame. If the guest stalls, close that disposable guest and check the profile. Do not work around a failure by attaching a real device.
