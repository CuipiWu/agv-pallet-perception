from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'camera_driver_py'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='cuicuisha',
    maintainer_email='1937911657@qq.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera_publisher_node = camera_driver_py.camera_publisher_node:main',
            'camera_publisher = camera_driver_py.camera_publisher:main',
            'camera_pallet_node = camera_driver_py.camera_pallet_node:main',
            'pallet_range_node = camera_driver_py.pallet_range_node:main',
            'calib_floor_node = camera_driver_py.calib_floor_node:main',
        ],
    },
)
