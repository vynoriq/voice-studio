"""python -m voicestudio [--port 3220] [--no-browser]"""
import argparse

from . import __version__
from .server import serve


def main() -> None:
    ap = argparse.ArgumentParser(prog='voicestudio', description='Vynoriq Voice Studio ' + __version__)
    ap.add_argument('--port', type=int, default=3220)
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()
    serve(a.port, not a.no_browser)


if __name__ == '__main__':
    main()
