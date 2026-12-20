#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage a temporary Q35 guest. The standalone preview uses no model."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


def command(image, root, *, model=None):
    if ',' in str(root):
        raise ValueError('QEMU staging directory must not contain commas')
    cpu = (['-machine','q35,accel=kvm','-cpu','host,pdpe1gb=off,x2apic=off',
            '-smp','8,sockets=1,cores=8,threads=1','-m','45056' if model=='122' else '8192']
           if model else ['-machine','q35,accel=tcg','-cpu','max,pdpe1gb=off','-m','256'])
    esp = root/'esp'
    boot = esp/'EFI/BOOT'
    boot.mkdir(parents=True)
    shutil.copyfile(image, boot/'BOOTX64.EFI')
    shutil.copyfile(image.parent/'OFL.txt', esp/'OFL.txt')
    shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd', root/'vars.fd')
    return ['qemu-system-x86_64', *cpu, '-nodefaults', '-device', 'qemu-xhci,addr=01.0',
            '-device', 'VGA,addr=02.0', '-nic', 'none',
            '-serial', 'null', '-monitor', 'none', '-no-reboot',
            '-drive', 'if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd',
            '-drive', f'if=pflash,format=raw,file={root}/vars.fd',
            '-drive', f'if=none,id=boot,format=raw,readonly=on,file=fat:{esp}',
            '-device', 'virtio-blk-pci,drive=boot,addr=03.0,bootindex=1',
            '-device', 'isa-debug-exit,iobase=0xf4,iosize=0x04']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        status = subprocess.run(command(args.image, Path(d)) + ['-display', 'gtk']).returncode
        if status not in (0, 33):
            raise SystemExit(f'QEMU exited with status {status}')
