# Setup method for ML model testing

install packages:
```bash
pip install -r requirments.txt
```

open jupyter notebook
``` bash
jupyter notebook
```

open test_DM_model.ipynb to play with the data.

# Create and upload private package to GCP

install related packages
```
python -m pip install --upgrade pip

pip install twine keyrings.google-artifactregistry-auth

pip install --upgrade pip setuptools wheel
```

create package (tempolary delete demo_data/ and documents/ and tests/)
``` 
python setup.py bdist_wheel
```

upload package to Articraft Registory
(repositry read/write authorized user is required for authentication.)
```
twine upload --repository-url https://asia-northeast1-python.pkg.dev/soxai-demo/python-packages/ dist/*
```
