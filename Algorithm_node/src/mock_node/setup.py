from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'mock_node'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # 添加 launch 文件
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        # 添加 config 文件
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        # 添加 scripts 文件
        (os.path.join('share', package_name, 'scripts'), glob('scripts/*.sh')),
    ],
    install_requires=[
        'setuptools',
        'numpy',
        'opencv-python',
    ],
    zip_safe=True,
    maintainer='ncku_csie_rl',
    maintainer_email='94117313+TienYuWu@users.noreply.github.com',
    description='Mock inference node for testing AI service base',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mock_node = mock_node.mock_node:main',
        ],
    },
)
