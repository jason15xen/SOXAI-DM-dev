# Setup method for ML model testing

We are using py310 as default python version.

install packages:
```bash
pip install -r requirments.txt
```

# Only test the data process
```bash
python -m pytest -s tests/test_data_process.py
```

# How to test:
```bash
python setup.py bdist_wheel
pip install -e .
pytest --junit-xml=test-results.xml
```

open jupyter notebook
``` bash
jupyter notebook
```

open test_DM_model.ipynb to play with the data.
# Refresh gcloud sdk login status:
```bash
gcloud auth login 
```

# Create and upload private package to Articraft Registry

install related packages
```
python -m pip install --upgrade pip

pip install twine keyrings.google-artifactregistry-auth

pip install --upgrade pip setuptools wheel
```

create package
``` 
python setup.py bdist_wheel
```

upload package to Articraft Registry
(repository read/write authorized user is required for authentication.)

For test:
```
twine upload --repository-url https://asia-northeast1-python.pkg.dev/soxai-demo/python-packages/ dist/*
```

For release:
```
twine upload --repository-url https://asia-northeast1-python.pkg.dev/soxai-api/soxai-sdk/ dist/*
```
