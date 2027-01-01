"""Flushed human-readable progress, separate from CLI JSON on stdout."""
import sys
from datetime import datetime


def report(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)
