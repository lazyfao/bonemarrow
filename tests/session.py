# SPDX-License-Identifier: Apache-2.0
"""Exercise the ordinary chat loop using the real prepared tables and synthetic steps."""
import subprocess
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from build import modes, VENDOR

model, folder = sys.argv[1:]
out = Path(folder)
objects = []
for name in ('src/numeric','src/dense_math','src/hybrid_math','vendor/llm-asm/math','vendor/llm-asm-tokenizer/merge'):
    obj = out/(Path(name).name+'.o')
    flags = VENDOR if name.endswith('/math') else []
    if name == 'src/numeric' and model == '122':
        flags = ['-DMW_Q6_AVX2','-DMW_Q8_FUSED']
    subprocess.run(['nasm','-Werror','-felf64',*flags,name+'.asm','-o',obj],check=True)
    objects.append(obj)
if model == '122':
    objects += ['src/gguf_math.c','src/smp_pages.c','src/nvme_profile.c','src/nvme_platform.c','src/stream_read.c']
exe = out/'session'
subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-no-pie','-mf16c','-ffp-contract=off',
                '-ffunction-sections','-fdata-sections','-Wl,--gc-sections','-Wl,--wrap=mw_text_step,--wrap=mw_text_advance',
                '-Isrc','-I'+folder,*modes(model),'tests/phase3_host.c','src/text_owner.c','src/text_math.c',
                'src/tokenizer.c','src/text_cycle_probe.c','src/image_sha256.c',*objects,'-lm','-o',exe],check=True)
subprocess.run([exe,out/'tokenizer.bin'],check=True,timeout=120)
