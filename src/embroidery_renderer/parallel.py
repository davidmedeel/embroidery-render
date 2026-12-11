"""Reparto del trabajo por franjas de filas entre hilos.

NumPy y scipy.ndimage liberan el GIL en sus bucles internos, así que las
operaciones píxel a píxel escalan bien con hilos. El resultado no depende del
número de hilos: cada franja escribe solo en sus propias filas.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TypeVar

T = TypeVar("T")

# Tope de hilos: más allá el ancho de banda de memoria deja de escalar.
MAX_WORKERS = 8
# Filas mínimas por franja; por debajo el coste de coordinación no compensa.
MIN_STRIP_ROWS = 96

_pool: ThreadPoolExecutor | None = None


def worker_count() -> int:
    """Hilos a usar (`EMBROIDERY_RENDER_THREADS` lo fija a mano).

    En el navegador (Pyodide, `sys.platform == "emscripten"`) no hay hilos: siempre 1.
    """
    if sys.platform == "emscripten":
        return 1
    env = os.environ.get("EMBROIDERY_RENDER_THREADS", "")
    if env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, min(os.cpu_count() or 1, MAX_WORKERS))


def _executor() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="emb-render")
    return _pool


def run_all(tasks: Sequence[Callable[[], T]]) -> list[T]:
    """Ejecuta tareas independientes en paralelo y devuelve sus resultados en orden."""
    if worker_count() == 1 or len(tasks) <= 1:
        return [task() for task in tasks]
    return [f.result() for f in [_executor().submit(task) for task in tasks]]


def for_each_strip(fn: Callable[[slice], None], n_rows: int) -> None:
    """Llama a `fn(slice_de_filas)` cubriendo `range(n_rows)` en franjas paralelas."""
    workers = worker_count()
    strips = max(1, min(workers, n_rows // MIN_STRIP_ROWS))
    if strips == 1:
        fn(slice(0, n_rows))
        return
    edges = [round(i * n_rows / strips) for i in range(strips + 1)]
    run_all([partial(fn, slice(a, b)) for a, b in zip(edges[:-1], edges[1:], strict=True)])
