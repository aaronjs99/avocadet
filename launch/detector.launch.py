#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Avocadet ROS2 Launch Configuration

This module provides launch configurations for the Avocadet detection system.
Supports various camera sources and detection modes.

Usage:
    ros2 launch avocadet detector.launch.py
    ros2 launch avocadet detector.launch.py image_topic:=/camera/color/image_raw

Author: Aaron JS
License: MIT
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """
    Generate the launch description for avocadet detector.

    Returns:
        LaunchDescription with all configured nodes and parameters.
    """

    # Declare launch arguments
    declared_arguments = [
        DeclareLaunchArgument(
            "config_dir",
            default_value="",
            description="Path to configuration directory (defaults to package config/)",
        ),
        DeclareLaunchArgument(
            "image_topic",
            default_value="",
            description="Input camera image topic (empty to use ros_topics.yaml)",
        ),
        DeclareLaunchArgument(
            "model_path",
            default_value="",
            description="Path to custom YOLO model weights (empty for default)",
        ),
        DeclareLaunchArgument(
            "confidence_threshold",
            default_value="-1.0",
            description="Detection confidence threshold (-1.0 to use yaml)",
        ),
        DeclareLaunchArgument(
            "backend",
            default_value="",
            description="Inference backend (empty to use detector.yaml)",
        ),
        DeclareLaunchArgument(
            "lens_model",
            default_value="",
            description="fisheye or pinhole (empty to use geometry.yaml)",
        ),
        DeclareLaunchArgument(
            "rectify_enabled",
            default_value="false",
            description="Turn rectification on, also when geometry.yaml has it off",
        ),
        DeclareLaunchArgument(
            "publish_annotated",
            default_value="true",
            description="Publish annotated images with bounding boxes",
        ),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="false",
            description="Use simulation time from Gazebo",
        ),
    ]

    # Detector node configuration
    detector_node = Node(
        package="avocadet",
        executable="detector_node.py",
        name="avocadet_detector",
        parameters=[
            {
                "config_dir": LaunchConfiguration("config_dir"),
                "image_topic": LaunchConfiguration("image_topic"),
                "model_path": LaunchConfiguration("model_path"),
                "confidence_threshold": LaunchConfiguration("confidence_threshold"),
                "backend": LaunchConfiguration("backend"),
                "lens_model": LaunchConfiguration("lens_model"),
                "rectify_enabled": LaunchConfiguration("rectify_enabled"),
                "publish_annotated": LaunchConfiguration("publish_annotated"),
                "use_sim_time": LaunchConfiguration("use_sim_time"),
            }
        ],
        output="screen",
        emulate_tty=True,
    )

    # Log launch configuration
    log_info = LogInfo(
        msg=[
            "Launching Avocadet detector. Image topic override: ",
            LaunchConfiguration("image_topic"),
            " Config dir: ",
            LaunchConfiguration("config_dir"),
        ]
    )

    return LaunchDescription(declared_arguments + [log_info, detector_node])
