"""Chat por consola.

    python -m percepcion.chat                       # modo interactivo
    python -m percepcion.chat "¿Quejas del mes 5?"  # una sola pregunta
"""

from __future__ import annotations

import sys

from .chatbot.agent import PerceptionAgent
from .config import get_settings
from .logging_conf import setup_logging


def _print(ans) -> None:
    print(f"\n{ans.text}\n")
    print(f"  periodo: {ans.parsed.scope_label} | registros: {ans.stats['registros']} | "
          f"citas válidas: {len(ans.cited_ids)} | {ans.latency_s}s | traza {ans.trace_id}\n")


def main() -> None:
    setup_logging("WARNING")
    agent = PerceptionAgent(get_settings())
    if len(sys.argv) > 1:
        _print(agent.ask(" ".join(sys.argv[1:])))
        return
    print("Chat de percepción de clientes. Escriba 'salir' para terminar.")
    while (q := input("> ").strip()).lower() not in {"salir", "exit", "quit"}:
        if q:
            _print(agent.ask(q))


if __name__ == "__main__":
    main()
