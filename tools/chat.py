#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Boot the graphical EFI in a disposable, network-free x86-64 KVM guest."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from console_fixture import command
from model import MODELS, padded

ROOT = Path(__file__).resolve().parents[1]


def launch(model, disk, tmp):
    disk = disk.resolve(strict=True)
    if not disk.is_file() or disk.stat().st_size != padded(MODELS[model][0]):
        raise ValueError('use the matching padded regular file from tools/model.py')
    device = {'driver':'raw', 'node-name':'weights', 'read-only':True,
              'file':{'driver':'file', 'filename':str(disk), 'read-only':True}}
    return command(ROOT/'build'/model/'BOOTX64.EFI', tmp, model=model) + [
        '-blockdev',json.dumps(device),'-device',
        'nvme,drive=weights,serial=MW-NATIVE-READ,bus=pcie.0,addr=05.0,logical_block_size=512,physical_block_size=512']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('disk',type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        status = subprocess.run(launch(args.model,args.disk,Path(tmp))+['-display','gtk']).returncode
    if status not in (0,33):
        raise SystemExit(f'QEMU exited with status {status}')
