from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="flood-diffusion",
    version="1.0.0",
    author="Flood Research Team",
    author_email="research@example.com",
    description="Diffusion models for flood prediction using geospatial data",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/flood-diffusion",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: GIS",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "flood-train=main:main",
            "flood-service=deploy.start_service:main",
        ],
    },
    include_package_data=True,
    package_data={
        "flood_diffusion": ["configs/*.yaml"],
    },
)