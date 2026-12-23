from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'camera_driver'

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
    description='Pure USB camera driver: publishes /camera/image_raw and /camera/image_rect',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'camera_publisher_node = camera_driver.camera_publisher_node:main',
            'image_decoder_node = camera_driver.image_decoder_node:main',
        ],
    },
)
