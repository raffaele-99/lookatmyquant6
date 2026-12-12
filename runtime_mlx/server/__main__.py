"""Allow running `python -m runtime_mlx.server`."""

from .app import main

if __name__ == "__main__":
    raise SystemExit(main())
