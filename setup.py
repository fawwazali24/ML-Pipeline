from setuptools import find_packages,setup
from typing import List

HYPEN_E_DOT='-e .'
def get_requirements(file_path:str)->List[str]:   #:str ->List[str] are type hints, for the sake of clarity and can be removed, no issue
    '''
    this fxn will return the list of requirements
    '''
    requirements=[]
    with open(file_path) as file_obj:
        requirements=file_obj.readlines()
        requirements=[req.replace("\n","")for req in requirements] # for each object in the list, replace \n with blank

        if HYPEN_E_DOT in requirements:
            requirements.remove(HYPEN_E_DOT)

setup(
name='MLProject',
version='0.0.1',
author='Fawwaz',
packages=find_packages(),
install_requires=get_requirements('requirements.txt')

)