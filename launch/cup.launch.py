"""Start the G1 cup detector on the existing RealSense topics."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    options = [
        DeclareLaunchArgument("backend", default_value="onnx", choices=["onnx", "pytorch"],
                              description="Jetson GPU via Docker or local PyTorch on CPU"),
        DeclareLaunchArgument("model", default_value="",
                              description="Optional model path, defaults to YOLOE on GPU or YOLO11n on CPU"),
        DeclareLaunchArgument("confidence", default_value="0.40", description="Detection threshold"),
        DeclareLaunchArgument("zone_min", default_value="[0.20, -0.50, -0.50]",
                              description="Lower XYZ bounds in base_link, metres"),
        DeclareLaunchArgument("zone_max", default_value="[0.47, 0.50, 0.285]",
                              description="Upper XYZ bounds in base_link, metres"),
        DeclareLaunchArgument("calibration", default_value="",
                              description="Optional torso calibration JSON, default is the URDF mount"),
    ]
    node = Node(
        package="g1_cup_detector", executable="cup_node.py", output="screen",
        sigterm_timeout="15",  # Allow the ONNX container to stop before escalating.
        parameters=[{
            "backend": LaunchConfiguration("backend"),
            "model": ParameterValue(LaunchConfiguration("model"), value_type=str),
            "confidence": ParameterValue(LaunchConfiguration("confidence"), value_type=float),
            "zone_min": LaunchConfiguration("zone_min"),
            "zone_max": LaunchConfiguration("zone_max"),
            "calibration": ParameterValue(LaunchConfiguration("calibration"), value_type=str),
        }],
        on_exit=Shutdown(reason="Cup detector stopped"),
    )
    return LaunchDescription([*options, node])
