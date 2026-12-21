# What ran, and what to reproduce

For the interactive USB boots and physical NVMe results, see [Qwen3.5-122B](PHYSICAL.md#tested-on-hardware) and [Qwen3.8-Flash-Next](FLASH_NEXT.md#tested-on-hardware). The earlier comparisons below use different builds.

## A model larger than its host's RAM

The 122B Q4_K_M image has 71.27 GiB of text tensor data. The routed experts alone take 65.25 GiB. The test machine had two Xeon E5-2680 v4 CPUs, 62.76 GiB of usable physical RAM and NVMe storage. Its Q35 guest had eight vCPUs and 44 GiB. The guest ran Metalwork after `ExitBootServices`; the hypervisor and virtual storage still ran on the host.

The guest allocates 6,464,311,296 bytes for fixed weights and 36,569,088,000 for 6,400 cache slots. Workspace, controller and control structures bring the main allocation to 43,461,427,200 bytes. The guest also needs the EFI image, firmware allocations and display. These counts are not total host memory use.

For each input position, each of 48 layers selects eight experts. A miss loads three matrices into one slot. The boot CPU submits up to three reads at once for a matrix. Seven workers verify disjoint segments while the next matrix transfers. A slot becomes visible only after verification. Workers then split the arithmetic by row. The 35B profile uses a smaller cache and a different verification schedule.

## A two-turn coding test

These are **earlier diagnostic measurements**, one run per configuration on 18 December 2026. The first prompt was:

> Python: implement gcd(a,b) with Euclid for signed integers and zeros. Only code, no fences.

Without clearing the context:

> What does your function return for (-54, 24)? Reply with only the integer.

| Measurement | Three-read baseline | Same reader + fused Q8 and unrolled SHA-256 |
|---|---:|---:|
| Startup to Ready, separate | 66.62 s | 58.87 s |
| Submit to first code on screen | 54.51 s | 46.40 s |
| Code decode rate shown | 0.87 tok/s | 1.02 tok/s |
| Code request to Ready | 100.46 s | 85.58 s |
| Follow-up to Ready | 38.21 s | 30.70 s |
| Sum of both response intervals | 138.67 s | 116.28 s |

The sum excludes startup and time between prompts. It includes final state checks. The change saved **16.15%** in this comparison. The same prompts produced the same 43 choices including two stop markers. Digests matched for 109 routing decisions (each covers all layers), 43 full score vectors and both conversation states. The unedited function passed ten cases and the next answer was `6`. The [screen](122b.png) is from the faster diagnostic, with a test-only selection counter. One answer does not establish general coding quality.

Across both requests: 33,490 cache hits and 8,366 misses. Those misses read 47,699,853,312 bytes of useful expert data, or 47,712,703,488 with sector padding. The screen's MiB/s measures useful bytes during guest read intervals, not the physical SSD's peak. Some verification overlaps those intervals. Don't add worker times to elapsed time.

We kept the three-read path. An intervening five-read test finished both requests in 133.50 s and improved the displayed read rate more than it improved the answers. Later experiments sharing work across prompt positions had modest or mixed end-to-end results. They're not in this build. Cache warmth below the VM, CPU placement and competing work were not controlled. No Linux performance advantage or guaranteed response time follows.

A separate single-CPU UEFI experiment on a physical machine also generated the function. It used firmware disk services and a fixed question. It was **not** this interactive multicore VM, and doesn't establish that its driver works on a physical NVMe controller.

## Release checks

- `make test`: a model-free QEMU/OVMF keyboard and screen run, native numerical and ABI checks, simulated NVMe completions and faults, cache eviction and corruption checks, row comparisons, small file-import cases and QEMU device creation with CPUs paused. The last check substitutes TCG and a small memory size; it does not test KVM.
- `make check-chat`: both ordinary EFI builds plus host tests using the real tokenizer, workspace, editor and synthetic model steps. The large profile also runs a full forward with zero-filled tensor data. No cloud requests or generated model answers.
- Before the BoneMarrow interface change, local release verification regenerated the tokenizer and merged header from the original inputs. That 122B image matched the prior optimized **ordinary** build through all loaded sections; only the PE checksum and file-name records differed. The earlier timing run used its diagnostic counterpart. The new display changes the image; these timings are not a benchmark of the rebranded build.

The new import and desktop launcher have not been tested together on a fresh full-size download with KVM. The checks above do not reproduce the historical timings. To compare another machine, start from an empty guest cache, use both prompts in order, record startup separately and report your CPU, guest RAM, QEMU version, backing storage, time to first displayed token and decode rate. The ordinary guest does not export a verification trace.
