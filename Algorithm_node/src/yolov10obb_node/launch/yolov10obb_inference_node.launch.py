#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import ExecuteProcess
import os

def generate_launch_description():
    """生成簡化的 mock inference node launch 描述"""

    # Mock inference node
    yolov10obb_proc = ExecuteProcess(
        cmd=[
            '/workspaces/AI_Robot_ws/Algorithm_ROS2_pkgs/src/yolov10obb_node/venv_yolov100bb/bin/python',
            '-m', 'yolov10obb_node.yolov10obb_node',
            '--ros-args',
            '-r', '__node:=yolov10obb_inference_node',
            '-r', '__ns:=/robot',
            '-r', 'ai_inference:=ai_inference',
            '-r', 'report_success:=report_success'
        ],
        output='screen',
        env={
            'PATH': '/workspaces/AI_Robot_ws/Algorithm_ROS2_pkgs/src/yolov10obb_node/venv_yolov100bb/bin:' + os.environ.get('PATH', ''),
            'PYTHONPATH': '/workspaces/AI_Robot_ws/Algorithm_ROS2_pkgs/src/yolov10obb_node/venv_yolov100bb/lib/python3.10/site-packages:' + os.environ.get('PYTHONPATH', ''),
            'LD_LIBRARY_PATH': os.environ.get('LD_LIBRARY_PATH', ''),
            'HOME': os.environ.get('HOME', '/root'),
            'LOGNAME': os.environ.get('LOGNAME', 'root'),
            'USER': os.environ.get('USER', 'root'),
        }
    )

    return LaunchDescription([
        yolov10obb_proc,
    ])
