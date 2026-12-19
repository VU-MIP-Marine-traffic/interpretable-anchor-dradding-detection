from setuptools import find_packages, setup

# Read the requirements.txt file
with open("requirements.txt") as f:
    required = f.read().splitlines()

setup(
    name="SEAuAIS",  # The name of your package
    version="0.1",  # The initial version of your package
    description="Maritime Surveillance with XAI",  # Short description
    author="Harald Vilhelm Skat-Rørdam",  # Your name (author of the package)
    author_email="harsk@dtu.dk",  # Your email
    packages=find_packages(where="src"),  # Automatically find packages in the src directory
    package_dir={"": "src"},  # Tell setuptools that package source code is under `src/`
    install_requires=required,
    classifiers=[
        "Programming Language :: Python :: 3",  # Metadata for the package
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8, <4",  # Python version requirement
)
