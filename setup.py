import setuptools

def _requires_from_file(filename):
    return open(filename).read().splitlines()

# you should update version.
setuptools.setup(
    name="SOXAI_SDK",
    version="0.0.28",
    install_requires=_requires_from_file('requirements.txt'),
    packages=["SOXAI_SDK", "SOXAI_SDK.util"],
)
