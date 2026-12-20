# Chrome ASCII animation

Run from the repository root with Python 3:

```sh
python3 ascii/play.py
```

The player selects 100×36 or 66×24 cells to fit the terminal. Use `--small` to force the compact version, `--mono` for terminal colors, `--once` to play one loop, or `--still` to print the first frame. Exit with Ctrl+C. Color playback requires an ANSI terminal with RGB support.

Each cycle has 100 frames at 25 frames per second. In each size directory, `frames.txt` contains consecutive frames as fixed-width ASCII rows ending in LF. The file `colors.rgb` begins with three background RGB bytes, followed by three RGB bytes per cell, in frame, row, and column order. `logo.txt` contains a static frame.
