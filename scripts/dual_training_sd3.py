import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rest_training.config import cli

if __name__ == '__main__':
    cli()
