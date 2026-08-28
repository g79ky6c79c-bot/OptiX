"""
Build de l'extension C++ d'OptiX.

    pip install pybind11
    python setup.py build_ext --inplace

Windows : necessite "Microsoft C++ Build Tools" (Visual Studio Installer).
Linux/macOS : g++ ou clang++ suffit.
Si la compilation echoue, OptiX bascule automatiquement sur le moteur
Python/NumPy de repli (optix/engine.py) : l'application reste fonctionnelle.
"""
import sys
from setuptools import setup, Extension

try:
    import pybind11
except ImportError:  # pragma: no cover
    sys.exit("pybind11 requis : pip install pybind11")

extra = ["-O3", "-std=c++17"]
link = []
if sys.platform == "win32":
    extra = ["/O2", "/std:c++17", "/EHsc", "/bigobj"]
elif sys.platform == "darwin":
    extra += ["-stdlib=libc++", "-mmacosx-version-min=10.14"]
else:
    extra += ["-fopenmp"]
    link += ["-fopenmp"]

ext = Extension(
    "optix_core",
    sources=["cpp/src/bindings.cpp"],
    include_dirs=[pybind11.get_include(), "cpp/include"],
    language="c++",
    extra_compile_args=extra,
    extra_link_args=link,
)

setup(
    name="optix-core",
    version="1.0.0",
    description="Moteur de pricing d'options OptiX (coeur C++)",
    ext_modules=[ext],
    python_requires=">=3.9",
)
