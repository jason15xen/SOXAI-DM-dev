from setuptools import setup

def _requires_from_file(filename):
    return open(filename).read().splitlines()

# you should update version.
setup(
    name="SOXAI_SDK",
    version="0.0.2",
    install_requires=_requires_from_file('requirements.txt'),
)
