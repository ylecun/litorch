#!/usr/bin/env python3
"""Fibonacci benchmark in Python (matching examples/core/bench_fib.scm)."""

import sys
import time


def fib_rec(n: int) -> int:
    if n < 2:
        return n
    return fib_rec(n - 1) + fib_rec(n - 2)


def fib_iter(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]}")

    t0 = time.perf_counter()
    r1 = fib_rec(30)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    r2 = 0
    for _ in range(10000):
        r2 = fib_iter(80)
    t3 = time.perf_counter()

    print(f"Python  fib_rec(30)          = {r1}  ({(t1 - t0) * 1000:.2f} ms)")
    print(f"Python  fib_iter(80) x10,000 = {r2}  ({(t3 - t2) * 1000:.2f} ms)")
