#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real PS/2 -> framebuffer path. QMP over pipes only."""
import json
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from console_fixture import command


def qcodes(text):
    """US set 1 subset used by the two algorithm requests and slash commands."""
    punctuation = {' ':'spc','.':'dot',',':'comma','/':'slash','?':'shift+slash',
                   ':':'shift+semicolon','(':'shift+9',')':'shift+0','-':'minus'}
    for c in text:
        if 'A'<=c<='Z':
            yield 'shift+'+c.lower()
        elif 'a'<=c<='z' or '0'<=c<='9':
            yield c
        else:
            yield punctuation[c]


def exercise(p, root, out):
    def receive():
        while select.select([p.stdout], [], [], 10)[0]:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError(f'premature QEMU exit {p.wait(timeout=2)}')
            data = json.loads(line)
            if 'event' not in data:
                return data
        raise TimeoutError('QMP')

    def qmp(name, **args):
        p.stdin.write((json.dumps(dict(execute=name, arguments=args))+'\n').encode())
        reply = receive()
        if 'return' not in reply:
            raise RuntimeError(reply)

    def keys(*codes):
        for code in codes:
            qmp('send-key', keys=[dict(type='qcode',data=k) for k in code.split('+')],
                **{'hold-time': 10})
            time.sleep(.05)

    def pixel(raw, x, y):
        start = (1024*y+x)*3
        return raw[start:start+3].hex()

    def capture(name, check):
        deadline = time.monotonic()+25
        while time.monotonic()<deadline:
            path = root/'sample.ppm'
            qmp('screendump', filename=str(path))
            header, size, depth, rgb = path.read_bytes().split(b'\n', 3)
            if (header,size,depth)==(b'P6',b'1024 768',b'255') and check(rgb):
                qmp('screendump', filename=str(out/(name+'.png')), format='png')
                return rgb
            time.sleep(.045)
        qmp("screendump", filename=str(out/("timeout-"+name+".png")), format="png")
        raise TimeoutError(name)

    assert 'QMP' in receive()
    qmp('qmp_capabilities')
    ready = lambda r: pixel(r,65,545)=='86dbac' and pixel(r,64,577)=='ffb279'
    copper = 'ffb279'
    capture('boot',lambda r: pixel(r,81,650)==copper and pixel(r,65,545)=='141c25')
    blank = capture('ready',ready)
    # Only the artwork band may move. Check two different frames with the
    # same editor, not two screenshots that differ because a key was pressed.
    def art(r): return r[120*3072:504*3072]
    def fixed(r): return r[:120*3072]+r[504*3072:]
    def moving(name,base):
        capture(name,lambda r: fixed(r)==fixed(base) and art(r)!=art(base))
    moving('idle',blank)
    keys('ret')
    rejected=capture('empty',lambda r: pixel(r,65,545)=='ff967f')
    moving('empty-moving',rejected)
    keys('slash',*'clear','ret')
    clean=capture('early-clear',ready)
    moving('early-clear-moving',clean)
    keys('tab')
    cell = 10
    before = capture('draft',lambda r: pixel(r,113+56*cell,600)==copper)
    moving('draft-moving',before)
    keys('home','x','left','delete','end','left','right')
    # Exact draft recovery exercises insertion, E0 navigation and deletion.
    capture('edited',lambda r: fixed(r)==fixed(before))
    keys('f1')
    guide=capture('help',lambda r: pixel(r,64,577)=='334351' and pixel(r,780,269)=='141c25')
    time.sleep(.45)
    capture('help-still',lambda r: r==guide)
    keys('esc')
    restored=capture('restored',lambda r: fixed(r)==fixed(before))
    moving('restored-moving',restored)
    keys('ret')
    busy = lambda r: pixel(r,65,545)=='82d6de'
    capture('prompt',lambda r: busy(r) and pixel(r,65,570)=='82d6de')
    keys('x','ret','esc','y')
    cancelled = capture('cancel',ready)
    assert cancelled[577*3072:]==before[577*3072:]
    assert art(cancelled)==bytes.fromhex('141c25')*(1024*384)
    time.sleep(.45)
    capture('cancel-still',lambda r: r==cancelled)
    keys('ret')
    capture('stream',lambda r: busy(r) and pixel(r,793,45)=='82d6de')
    keys('x','ret','esc')
    stopped = capture('stopped',ready)
    assert stopped[577*3072:]==blank[577*3072:]
    keys('a','ret')
    capture('followup',busy)
    capture('answer',ready)
    keys('slash',*'clear','ret')
    clear=capture('cleared',lambda r: ready(r) and pixel(r,581,45)=='334351')
    assert clear[90*3072:536*3072]==cancelled[90*3072:536*3072]
    time.sleep(.45)
    capture('cleared-still',lambda r: r==clear)
    # Latest allowable near-word breaks leave room for the fourth line.
    keys(*qcodes(('W'*64+' ')*3+'9'*61))
    capture('maximum',lambda r: pixel(r,113+10*61,660)==copper)
    keys('x','ret')
    capture('overflow',lambda r: pixel(r,65,545)=='ff967f' and pixel(r,723,660)==copper)
    keys('esc')
    keys('slash',*'quit','ret')
    assert p.wait(timeout=5)==33
    events=(out/'events.txt').read_text().splitlines()
    assert [e.split()[0][9:] for e in events if not e.startswith('MW-LOCAL-EDIT ')]==[
        'READY','CLEAR','READY','ACCEPT','CANCEL','READY','ACCEPT','INTERRUPT','READY','ACCEPT','COMPLETE','READY','CLEAR','READY','QUIT','DONE']
    print('Phase 3 Q35 timer wake, cancel, draft recovery, stop, follow-up, clear and quit passed',out)
    return


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    image = Path(sys.argv[1]).resolve()
    out = Path(tempfile.mkdtemp(prefix='screens-',dir=image.parent))
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        proc = subprocess.Popen(command(image,root)+['-display','none','-qmp','stdio',
            '-debugcon','file:'+str(out/'events.txt'),'-global','isa-debugcon.iobase=0xe9'],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        try:
            exercise(proc,root,out)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
