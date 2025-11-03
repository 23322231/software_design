from setuptools import find_packages, setup
import os
from glob import glob
import os
os.environ['VIRTUAL_ENV'] = '/workspaces/AI_Robot_ws/Algorithm_ROS2_pkgs/venv_yolov100bb'
os.environ['PATH'] = f"/workspaces/AI_Robot_ws/Algorithm_ROS2_pkgs/venv_yolov100bb/bin:" + os.environ['PATH']
package_name = 'yolov10obb_node'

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
        'ultralytics',
        'torch',
        'torchvision',
        'scipy',
        'matplotlib',
    ],
    zip_safe=True,
    maintainer='ncku_csie_rl',
    maintainer_email='94117313+TienYuWu@users.noreply.github.com',
    description='Mock inference node for testing AI service base',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'yolov10obb_node = yolov10obb_node.yolov10obb_node:main',
        ],
    },
)
