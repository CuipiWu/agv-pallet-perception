from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'lidar_perception'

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
            'line_extractor_node = lidar_perception.line_extractor_node:main',
            'my_rplidar_driver = lidar_perception.my_rplidar_driver:main',
            'my_scan_filter = lidar_perception.my_scan_filter:main',
            'trapezoid_estop_node = lidar_perception.trapezoid_estop_node:main',
            "trapezoid_estop_test_node = lidar_perception.trapezoid_estop_test_node:main",
            "euclidean_cluster_node = lidar_perception.EuclideanClusterNode:main",
            'my_rplidar_driver4k = lidar_perception.my_rplidar_driver4k:main',
            'pallet_detect_node = lidar_perception.pallet_pose_node:main',
            'lidar_pallet_node = lidar_perception.lidar_pallet_node:main',
            'pallet_fusion_node = lidar_perception.pallet_fusion_node:main',
        ],
    },
)
