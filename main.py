import os
from functools import lru_cache


def _size_data(n):
    size = n * n
    full = (1 << n) - 1
    rows = tuple(tuple(range(i, i + n)) for i in range(0, size, n))
    cols = tuple(tuple(range(i, size, n)) for i in range(n))
    units = rows + cols
    cell_bits = tuple(1 << i for i in range(size))
    unit_cells = tuple(sum(cell_bits[i] for i in unit) for unit in units)
    dirty_at = tuple((1 << (i // n)) | (1 << (n + i % n)) for i in range(size))
    peers = tuple(
        tuple(j for j in rows[i // n] + cols[i % n] if j != i)
        for i in range(size)
    )
    # 上邻格用当前格的最小值，下邻格用当前格的最大值。
    larger = tuple(full & (-2 * (m & -m)) for m in range(full + 1))
    smaller = (0,) + tuple((1 << (m.bit_length() - 1)) - 1 for m in range(1, full + 1))
    counts = tuple(mask.bit_count() for mask in range(full + 1))
    return full, units, cell_bits, unit_cells, dirty_at, peers, larger, smaller, counts


_cached_size_data = lru_cache(maxsize=8)(_size_data)


def solve(n, givens, edges):
    size = n * n
    # 候选掩码表随尺寸指数增长，大尺寸只在当前题中保留。
    full, units, cell_bits, unit_cells, dirty_at, peers, larger, smaller, counts = (
        _cached_size_data(n) if n <= 12 else _size_data(n)
    )
    above = [[] for _ in range(size)]
    below = [[] for _ in range(size)]
    for lo, hi in edges:
        above[lo].append(hi)
        below[hi].append(lo)
    domains = [1 << (v - 1) if v else full for v in givens]

    if edges:
        # 拓扑顺序一次穿透整条不等式链；同一行或列的祖先还必须互异。
        degree = [len(p) for p in below]
        order = [i for i in range(size) if not degree[i]]
        for i in order:
            for j in above[i]:
                degree[j] -= 1
                if degree[j] == 0:
                    order.append(j)
        for seq, incoming, bounds, ascending in (
            (order, below, larger, True),
            (reversed(order), above, smaller, False),
        ):
            reached = [0] * size
            for i in seq:
                d = domains[i]
                seen = 0
                for j in incoming[i]:
                    d &= bounds[domains[j]]
                    seen |= reached[j] | cell_bits[j]
                if seen:
                    reached[i] = seen
                    count = max((seen & unit).bit_count() for unit in unit_cells)
                    d &= full ^ ((1 << count) - 1) if ascending else full >> count
                if not d:
                    return None
                domains[i] = d

    priority = sorted(range(size), key=lambda i: -len(above[i]) - len(below[i]))

    def propagate(d, pending, dirty):
        while pending or dirty:
            while pending:
                bit = pending & -pending
                pending ^= bit
                i = bit.bit_length() - 1
                m = d[i]
                if m & (m - 1) == 0:
                    for j in peers[i]:
                        old = d[j]
                        if old & m:
                            new = old ^ m
                            if not new:
                                return False
                            d[j] = new
                            pending |= cell_bits[j]
                            dirty |= dirty_at[j]
                for neighbors, allowed in ((above[i], larger[m]), (below[i], smaller[m])):
                    for j in neighbors:
                        old = d[j]
                        new = old & allowed
                        if new != old:
                            if not new:
                                return False
                            d[j] = new
                            pending |= cell_bits[j]
                            dirty |= dirty_at[j]
            if not dirty:
                break
            bit = dirty & -dirty
            dirty ^= bit
            unit = units[bit.bit_length() - 1]
            seen = repeated = 0
            for i in unit:
                m = d[i]
                repeated |= seen & m
                seen |= m
            if seen != full:
                return False
            unique = seen ^ repeated
            pairs = set()
            for i in unit:
                m = d[i]
                forced = m & unique
                if forced:
                    if forced & (forced - 1):
                        return False
                    if forced != m:
                        d[i] = forced
                        pending |= cell_bits[i]
                        dirty |= dirty_at[i]
                elif counts[m] == 2:
                    if m not in pairs:
                        pairs.add(m)
                    else:
                        # 两格占住这两个数，其余格都可删去这两个候选。
                        matched = 0
                        for j in unit:
                            old = d[j]
                            if old == m:
                                matched += 1
                            elif old & m:
                                new = old & ~m
                                if not new:
                                    return False
                                d[j] = new
                                pending |= cell_bits[j]
                                dirty |= dirty_at[j]
                        if matched != 2:
                            return False
                        break
        return True

    def search(d, pending, dirty):
        if not propagate(d, pending, dirty):
            return None
        best = n + 1
        i = -1
        for j in priority:
            count = counts[d[j]]
            if 1 < count < best:
                i = j
                best = count
                if count == 2:
                    break
        if i < 0:
            return d
        remaining = d[i]
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            child = d.copy()
            child[i] = bit
            result = search(child, cell_bits[i], dirty_at[i])
            if result is not None:
                return result
        return None

    result = search(domains, (1 << size) - 1, (1 << (2 * n)) - 1)
    return [mask.bit_length() for mask in result] if result is not None else None


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = next(name for name in os.listdir(input_dir) if name.endswith(".in"))
    with open(os.path.join(input_dir, name), "rb") as source:
        values = iter(map(int, source.read().split()))
    lines = []
    for _ in range(next(values)):
        n, k = next(values), next(values)
        givens = [next(values) for _ in range(n * n)]
        edges = [
            (next(values) * n + next(values), next(values) * n + next(values))
            for _ in range(k)
        ]
        result = solve(n, givens, edges)
        if result is None:
            raise ValueError("unsatisfiable puzzle")
        for start in range(0, n * n, n):
            lines.append(" ".join(map(str, result[start:start + n])))
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, name[:-3] + ".out"), "wb") as target:
        target.write(("\n".join(lines) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
