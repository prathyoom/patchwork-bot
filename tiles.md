# Patch values

Extracted from [`python/patchwork_game.py`](https://github.com/hyukn/patchwork-rl/blob/master/python/patchwork_game.py) in `PatchLib`.

`button cost` is `bc`, `time cost` is `tc`, and `income` is `br`. Shapes retain the source's `0`/`1` matrices, where `1` is an occupied square. During placement, legal destination squares on the human player board are highlighted. Clicking a highlighted square maps the selected reference tile of the patch to that exact square. The source includes the special 1×1 patch separately; the 33 regular patches are listed below.

| ID | Button cost | Time cost | Income | Shape |
| --- | ---: | ---: | ---: | --- |
| 21 | 2 | 1 | 0 | `11` |
| 31 | 2 | 2 | 0 | `111` |
| 32 | 1 | 3 | 0 | `11 / 10` |
| 33 | 3 | 1 | 0 | `11 / 10` |
| 41 | 2 | 2 | 0 | `111 / 010` |
| 42 | 3 | 2 | 1 | `011 / 110` |
| 43 | 3 | 3 | 1 | `1111` |
| 44 | 4 | 2 | 1 | `111 / 100` |
| 45 | 6 | 5 | 2 | `11 / 11` |
| 46 | 4 | 6 | 2 | `111 / 100` |
| 47 | 7 | 6 | 3 | `011 / 110` |
| 51 | 2 | 2 | 0 | `111 / 110` |
| 52 | 1 | 2 | 0 | `111 / 101` |
| 53 | 7 | 1 | 1 | `11111` |
| 54 | 3 | 4 | 1 | `1111 / 0100` |
| 55 | 2 | 3 | 1 | `0111 / 1100` |
| 56 | 10 | 3 | 2 | `1111 / 1000` |
| 57 | 5 | 4 | 2 | `010 / 111 / 010` |
| 58 | 5 | 5 | 2 | `100 / 111 / 100` |
| 59 | 10 | 4 | 3 | `001 / 011 / 110` |
| 60 | 0 | 3 | 1 | `0100 / 1111 / 0100` |
| 61 | 4 | 2 | 0 | `0111 / 1110` |
| 62 | 2 | 1 | 0 | `0010 / 1111 / 0100` |
| 63 | 1 | 2 | 0 | `0001 / 1111 / 1000` |
| 64 | 1 | 5 | 1 | `1111 / 1001` |
| 65 | 7 | 4 | 2 | `1111 / 0110` |
| 66 | 3 | 6 | 2 | `010 / 111 / 101` |
| 67 | 7 | 2 | 2 | `1000 / 1111 / 1000` |
| 68 | 10 | 5 | 3 | `1111 / 1100` |
| 69 | 8 | 6 | 3 | `001 / 111 / 110` |
| 71 | 2 | 3 | 0 | `111 / 010 / 111` |
| 72 | 1 | 4 | 1 | `00100 / 11111 / 00100` |
| 81 | 5 | 3 | 1 | `0110 / 1111 / 0110` |

## Special patch

| ID | Button cost | Time cost | Income | Shape |
| --- | ---: | ---: | ---: | --- |
| 11 | 0 | 0 | 0 | `1` |
