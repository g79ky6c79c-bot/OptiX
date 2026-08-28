#!/usr/bin/env python3
"""Point d'entree d'OptiX : lance le dashboard."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from optix.web.app import main

if __name__ == "__main__":
    main()
