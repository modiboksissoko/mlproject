from setuptools import setup, find_packages
from typing import List
def get_requirement(filepath: str) -> List[str]:
    requirements = []
    HYPEN_E_dot = "-e ."

    with open(filepath, "r") as f:
        requirements = f.readlines()
        requirements = [req.replace("\n", "") for req in requirements]
        if HYPEN_E_dot in requirements:
            requirements.remove(HYPEN_E_dot)
    return requirements

setup(
    name = "mlproject",
    version = "0.0.0.1",
    author = "Modibo khane sissoko",
    author_email = "modiboksissoko@gmail.com",
    packages= find_packages(),
    install_requires= get_requirement("requirement.txt")
)