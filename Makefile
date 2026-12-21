# SPDX-License-Identifier: Apache-2.0
PYTHON ?= python3
HOST = gcc -std=c11 -O2 -Wall -Wextra -Werror -Isrc
PREVIEW = build/preview/BOOTX64.EFI
UI = tests/local_fixture.c src/local_chat.c src/local_screen.c src/nvme_profile.c src/nvme_platform.c

.PHONY: all preview run test console-check chat35 chat122 check-chat physical122 check-physical check-physical122 physical-next check-next-storage
.DELETE_ON_ERROR:
all: preview
preview: $(PREVIEW)
run: preview
	$(PYTHON) -B tools/console_fixture.py $(PREVIEW)

$(PREVIEW): $(UI) assets/intro/frames.txt assets/intro/colors.rgb $(wildcard src/*.h) tools/console_font.py vendor/console-font/OFL.txt Makefile
	mkdir -p $(@D)
	$(PYTHON) -B tools/console_font.py $(@D)
	x86_64-w64-mingw32-gcc -std=c11 -O2 -ffreestanding -fno-builtin -fno-stack-protector -fno-asynchronous-unwind-tables \
	  -mgeneral-regs-only -mno-red-zone -mabi=sysv -D_WIN64 -Wall -Wextra -Werror -DMW_LOCAL_FIXTURE -DMW_PHASE3 -Isrc -I$(@D) \
	  -nostdlib -Wl,--subsystem,10,--entry,fixture,--image-base,0,--enable-reloc-section,--no-insert-timestamp $(UI) -o $@

console-check: preview
	$(PYTHON) -B tests/local_chat.py $(PREVIEW)

test: console-check
	nasm -Werror -felf64 tests/abi_check.asm -o build/abi.o
	gcc -shared -Wl,-z,noexecstack build/abi.o -o build/libmw_abi.so
	nasm -Werror -felf64 -DMW_Q8_FUSED -DMW_Q6_AVX2 src/numeric.asm -o build/numeric.o
	gcc -shared -Wl,-z,noexecstack build/numeric.o -o build/numeric.so
	$(PYTHON) -B tests/numeric_check.py --library build/numeric.so
	$(HOST) -DMW_STREAM_DIRECT_SLOTS -DMW_STREAM_WIDE_SLOTS -DMW_STREAM_BATCH3 -ffreestanding -fno-builtin \
	  -fno-tree-loop-distribute-patterns tests/nvme_core_host.c src/nvme_core.c -o build/nvme
	build/nvme
	$(HOST) -DMW_STREAM_DIRECT_SLOTS -DMW_LOCAL_CHAT -DMW_PHASE3 -DMW_CHAT_TEST_CLOCK -funroll-loops \
	  tests/stream_host.c src/stream_read.c src/image_sha256.c -o build/cache
	build/cache
	$(HOST) -DMW_STREAM_DIRECT_SLOTS -DMW_STREAM_PARALLEL_HASH -DMW_STREAM8 -DMW_STREAM_SHA7 -funroll-loops \
	  tests/stream_host.c src/stream_read.c src/image_sha256.c -o build/cache7
	build/cache7
	$(PYTHON) -B tests/release.py
	$(PYTHON) -B tests/physical.py

chat35:
	$(PYTHON) -B tools/build.py 35
chat122:
	$(PYTHON) -B tools/build.py 122
check-chat:
	$(PYTHON) -B tools/build.py 35 --test
	$(PYTHON) -B tools/build.py 122 --test

# Returning UEFI application for a physical machine, docs/PHYSICAL.md.
physical122:
	$(PYTHON) -B tools/physical.py
check-physical:
	$(PYTHON) -B tests/physical.py
check-physical122: physical122
	$(PYTHON) -B tests/physical.py --image build/physical122/BOOTX64.EFI

# Flash Next reads its image BASE_BYTES into the drive. The headers and manifest stay in build/next-input.
BASE_BYTES ?= 0
physical-next:
	$(PYTHON) -B tools/physical.py next --base-bytes $(BASE_BYTES)
check-next-storage:
	$(PYTHON) -B tests/next_storage.py
