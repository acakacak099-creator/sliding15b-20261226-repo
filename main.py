"""Exact 15-puzzle solver: A* with additive pattern-database heuristics.

Two disjoint 5-5-5 tile partitions, each also read under the board
transpose, give four admissible lower bounds (Manhattan distance plus a
precomputed pattern-database delta per partition).  The search is a
plain exact A*: buckets by f = g + h, highest g first inside a bucket,
a transposition table keeping the best g seen per board.  It returns
only when the goal board is popped, so the answer is proven optimal.

The six delta tables (one per tile group) are stored in table.txt as
one zlib-deflated, base64-encoded blob of 6 * 16**5 bytes; entry i of a
group table is (pattern-database value - Manhattan part) for the tile
positions packed base-16 into i.
"""
import base64
import os
import zlib

PARTS = (
    ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)),
)



def _build():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        raw = zlib.decompress(base64.b64decode(fh.read()))
    tabs = [raw[i * 1048576:(i + 1) * 1048576] for i in range(6)]
    # S[t]: tile that sits at the transposed home of t; T[cell]: transposed cell.
    S = [0] * 16
    for t in range(1, 16):
        r, c = divmod(t - 1, 4)
        S[t] = c * 4 + r + 1
    T = [c * 4 + r for r in range(4) for c in range(4)]
    md = [[0] * 16 for _ in range(16)]
    for t in range(1, 16):
        gr, gc = divmod(t - 1, 4)
        row = md[t]
        for cell in range(16):
            r, c = divmod(cell, 4)
            row[cell] = abs(r - gr) + abs(c - gc)
    nbr = []
    for cell in range(16):
        r, c = divmod(cell, 4)
        nb = []
        if r > 0:
            nb.append(cell - 4)
        if r < 3:
            nb.append(cell + 4)
        if c > 0:
            nb.append(cell - 1)
        if c < 3:
            nb.append(cell + 1)
        nbr.append(tuple(nb))
    # Per partition, per tile: group index, pack coefficient, pack shift,
    # and the same for the transposed reading.
    part_info = []
    for groups in PARTS:
        grp = [0] * 16
        coef = [0] * 16
        shift = [0] * 16
        for gi, g in enumerate(groups):
            for i, t in enumerate(g):
                grp[t] = gi
                coef[t] = (1 << (4 * i)) << (20 * gi)
                shift[t] = 20 * gi
        dgrp = [0] * 16
        dcoef = [0] * 16
        dshift = [0] * 16
        for t in range(1, 16):
            dt = S[t]
            dgrp[t] = grp[dt]
            dcoef[t] = coef[dt]
            dshift[t] = shift[dt]
        part_info.append((grp, coef, shift, dgrp, dcoef, dshift))
    # Combined transition constants indexed by (tile, blank, cell):
    # for each partition (pack delta, index unit, group, shift,
    # transposed pack delta, transposed unit, transposed group,
    # transposed shift) then Manhattan delta, blank-cell, T[blank]-T[cell].
    trans = [None] * 4096
    for tile in range(1, 16):
        for blank in range(16):
            for cell in nbr[blank]:
                entry = []
                for grp, coef, shift, dgrp, dcoef, dshift in part_info:
                    entry += [
                        (blank - cell) * coef[tile], coef[tile] >> shift[tile],
                        grp[tile], shift[tile],
                        (T[blank] - T[cell]) * dcoef[tile],
                        dcoef[tile] >> dshift[tile], dgrp[tile], dshift[tile],
                    ]
                entry += [md[tile][blank] - md[tile][cell],
                          blank - cell, T[blank] - T[cell]]
                trans[(tile << 8) | (blank << 4) | cell] = tuple(entry)
    return tabs, S, T, md, nbr, trans


TABS, _S, _T, _MD, _NBR, _TRANS = _build()
_GOAL = sum((c + 1) << (4 * c) for c in range(15))
_SH = [4 * i for i in range(16)]


def _init(tiles):
    board = blank = manh = 0
    pos = [0] * 16
    md = _MD
    for cell, t in enumerate(tiles):
        board |= t << (4 * cell)
        pos[t] = cell
        if t == 0:
            blank = cell
        else:
            manh += md[t][cell]
    packs = []
    sums = []
    S = _S
    T = _T
    for pi, groups in enumerate(PARTS):
        pack = dpack = 0
        for gi, g in enumerate(groups):
            idx = didx = 0
            for i, t in enumerate(g):
                idx |= pos[t] << (4 * i)
                didx |= T[pos[S[t]]] << (4 * i)
            pack |= idx << (20 * gi)
            dpack |= didx << (20 * gi)
        base = 3 * pi
        ds = (TABS[base][pack & 1048575]
              + TABS[base + 1][(pack >> 20) & 1048575]
              + TABS[base + 2][(pack >> 40) & 1048575])
        dds = (TABS[base][dpack & 1048575]
               + TABS[base + 1][(dpack >> 20) & 1048575]
               + TABS[base + 2][(dpack >> 40) & 1048575])
        packs += [pack, dpack]
        sums += [ds, dds]
    return board, blank, manh, packs, sums


def solve(tiles):
    board, blank, manh, packs, sums = _init(tiles)
    p0, dp0, p1, dp1 = packs
    s0, ds0, s1, ds1 = sums
    h = manh + max(sums)
    buckets = [[] for _ in range(140 << 7)]
    maxg = [-1] * 140
    buckets[h << 7].append(
        (board, blank, 0, manh, p0, dp0, p1, dp1, s0, ds0, s1, ds1, -1))
    maxg[h] = 0
    seen = {board: 0}
    f = h
    nbr = _NBR
    goal = _GOAL
    tabs = TABS
    trans = _TRANS
    shl = _SH
    while f < 140:
        mg = maxg[f]
        base = f << 7
        while mg >= 0 and not buckets[base + mg]:
            mg -= 1
        maxg[f] = mg
        if mg < 0:
            f += 1
            continue
        (board, blank, g, manh, p0, dp0, p1, dp1,
         s0, ds0, s1, ds1, prev) = buckets[base + mg].pop()
        if board == goal:
            return g
        if seen.get(board, 999) < g:
            continue
        ng = g + 1
        bb = blank << 4
        sb = shl[blank]
        for cell in nbr[blank]:
            if cell == prev:
                continue
            sc = shl[cell]
            tile = (board >> sc) & 15
            nb = board ^ (tile << sc) ^ (tile << sb)
            if seen.get(nb, 999) <= ng:
                continue
            seen[nb] = ng
            (pd0, u0, gi0, sh0, dpd0, du0, dgi0, dsh0,
             pd1, u1, gi1, sh1, dpd1, du1, dgi1, dsh1,
             mdelta, dbc, dtbc) = trans[(tile << 8) | bb | cell]
            oi = (p0 >> sh0) & 1048575
            ns0 = s0 - tabs[gi0][oi] + tabs[gi0][oi + dbc * u0]
            oi = (dp0 >> dsh0) & 1048575
            nds0 = ds0 - tabs[dgi0][oi] + tabs[dgi0][oi + dtbc * du0]
            oi = (p1 >> sh1) & 1048575
            ns1 = s1 - tabs[3 + gi1][oi] + tabs[3 + gi1][oi + dbc * u1]
            oi = (dp1 >> dsh1) & 1048575
            nds1 = ds1 - tabs[3 + dgi1][oi] + tabs[3 + dgi1][oi + dtbc * du1]
            nmanh = manh + mdelta
            m = ns0
            if nds0 > m:
                m = nds0
            if ns1 > m:
                m = ns1
            if nds1 > m:
                m = nds1
            cf = ng + nmanh + m
            if cf < f:
                f = cf
            buckets[(cf << 7) + ng].append(
                (nb, cell, ng, nmanh, p0 + pd0, dp0 + dpd0,
                 p1 + pd1, dp1 + dpd1, ns0, nds0, ns1, nds1, blank))
            if ng > maxg[cf]:
                maxg[cf] = ng
    raise ValueError("unsolvable board")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    names.sort()
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            nums = list(map(int, fh.read().split()))
        answers = [str(solve(nums[i:i + 16]))
                   for i in range(0, len(nums), 16)]
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(answers) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
