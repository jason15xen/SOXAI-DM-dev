import setuptools

def _requires_from_file(filename):
    requires = []
    with open(filename) as f:
        for line in f:
            line = line.strip()
            # 跳过空行、注释、pip 选项行
            if not line or line.startswith("#") or line.startswith("--"):
                continue
            requires.append(line)
    return requires

setuptools.setup(
    name="SOXAI_SDK",
    version="0.4.10",
    install_requires=_requires_from_file('requirements.txt'),
    packages=["SOXAI_SDK", "SOXAI_SDK.util"],
    include_package_data=True,                 # 继续保留
    package_data={
        # Package data files to include
        "SOXAI_SDK.util": ["*.pth"],
    },
)
