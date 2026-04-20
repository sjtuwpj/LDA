from setuptools import setup
from Cython.Build import cythonize

setup(
    ext_modules=cythonize("cython_tokenize.pyx", language_level=3)
)
