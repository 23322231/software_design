#!/usr/bin/env python3

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    """生成簡化的 mock inference node launch 描述"""

    # Launch arguments
    node_name_arg = DeclareLaunchArgument(
        'node_name',
        default_value='mock_inference_node',
        description='Mock 推理節點名稱'
    )

    # Mock inference node
    mock_node = Node(
        package='mock_node',
        executable='mock_node',
        namespace='robot',
        name=LaunchConfiguration('node_name'),
        output='screen',
        parameters=[],
        remappings=[
            ('ai_inference', 'ai_inference'),
            ('report_success', 'report_success'),
        ]
    )

    return LaunchDescription([
        node_name_arg,
        mock_node,
    ])
