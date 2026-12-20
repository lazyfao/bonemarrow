#!/usr/bin/env python3
"""Play precomputed Bone Marrow ASCII frames on an ANSI terminal."""
import argparse
import os
from pathlib import Path
from shutil import get_terminal_size
import sys
import time

ROOT = Path(__file__).resolve().parent
FPS = 25


def load_frames(name, compact):
    w, h = (66, 24) if compact else (100, 36)
    folder = ROOT / name / f"{w}x{h}"
    rows = (folder / "frames.txt").read_bytes().splitlines()
    colors = (folder / "colors.rgb").read_bytes()
    if (len(rows) % h or not rows or len(colors) != 3 + 3*w*len(rows)
            or any(len(row) != w for row in rows)):
        raise ValueError("Invalid frame size")
    return w, h, rows, colors


def encode(i, w, h, rows, colors, mono):
    lines = []
    for y in range(h):
        row = i*h+y
        if mono:
            lines.append(rows[row])
            continue
        output = bytearray()
        prev = None
        for x, ch in enumerate(rows[row]):
            offset = 3 + 3*(row*w+x)
            c = colors[offset:offset+3]
            if ch != 32 and c != prev:
                output.extend(b"\x1b[38;2;%d;%d;%dm" % tuple(c))
                prev = c
            output.append(ch)
        lines.append(bytes(output))
    return lines


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["chrome"], default="chrome", nargs="?")
    parser.add_argument("--small", action="store_true", help="Force the 66 x 24 grid")
    parser.add_argument("--mono", action="store_true", help="Keep terminal colors")
    parser.add_argument("--once", action="store_true", help="Show one full cycle")
    parser.add_argument("--still", action="store_true", help="Print one plain ASCII frame")
    opts = parser.parse_args()
    out = sys.stdout.buffer
    if opts.still or not out.isatty() or os.environ.get("TERM") == "dumb":
        dim = "66x24" if opts.small else "100x36"
        out.write((ROOT / opts.name / dim / "logo.txt").read_bytes())
        return
    if os.name == "nt":
        os.system("")
    mono = opts.mono or "NO_COLOR" in os.environ
    last = None
    start = time.monotonic()
    cache = {}
    try:
        out.write(b"\x1b[?1049h\x1b[?25l\x1b[?7l")
        while True:
            size = get_terminal_size()
            if size != last:
                compact = opts.small or size.columns < 100 or size.lines < 36
                w, h, rows, colors = load_frames(opts.name, compact)
                count = len(rows)//h
                if size.columns < w or size.lines < h:
                    raise SystemExit("Minimum terminal size: 66 x 24")
                x, y = (size.columns-w)//2+1, (size.lines-h)//2+1
                cache.clear()
                out.write(b"\x1b[0m")
                if not mono:
                    out.write(b"\x1b[48;2;%d;%d;%dm" % tuple(colors[:3]))
                out.write(b"\x1b[2J")
                last = size
            tick = int((time.monotonic()-start)*FPS)
            if opts.once and tick >= count:
                return
            i = tick % count
            if i not in cache:
                lines = encode(i, w, h, rows, colors, mono)
                cache[i] = b"".join(b"\x1b[%d;%dH" % (y+j, x) + row for j, row in enumerate(lines))
            out.write(cache[i])
            out.flush()
            time.sleep(max(0, start+(tick+1)/FPS-time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        out.write(b"\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        out.flush()


if __name__ == "__main__":
    run()
