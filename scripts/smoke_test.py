import importlib
import os
import sys


def main() -> None:
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)

    importlib.import_module("src.app")
    print("smoke_test_ok")


if __name__ == "__main__":
    main()
