"""ROS2 lane (I6) in one command: map, robot (simulated cart), lidar from the splat, Nav2, rosbridge, RViz.

    ros2 launch /mnt/c/Users/PC/challenge-03-miras/scripts/ros/or_twin.launch.py \
        release:=/mnt/c/Users/PC/challenge-03-miras/release/v_semi2 \
        map:=/mnt/c/Users/PC/challenge-03-miras/ros_out/semi2/map.yaml rviz:=true

Drive it:  RViz "2D Goal Pose" (Nav2), or in another terminal (teleop overrides Nav2 while keys are held)
           ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=cmd_vel_teleop
Teleport:  RViz "2D Pose Estimate".
Args: nav:=false (no Nav2), gui:=false (no joint sliders), rviz:=true, cloud_opacity, cloud_crop, voxel.
Frames: world (= map frame) -> odom -> base_link (cart_sim.py) -> URDF links.
Web viewer connects to ws://<laptop-ip>:9090: /joint_states, /robot_pose, /plan, /closest_surface,
/object_distances. Expert-delivery releases (scripts/tools/import_semifinal.py) add /scene_mesh, /scene_objects,
/scene_measurements.
"""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = Path(__file__).resolve().parent
NAV2_NODES = {"controller_server": "nav2_controller", "planner_server": "nav2_planner",
              "behavior_server": "nav2_behaviors", "bt_navigator": "nav2_bt_navigator"}  # executable: package


def setup(context):
    release = Path(LaunchConfiguration("release").perform(context))
    scene = json.loads((release / "scene.json").read_text())
    urdf_path = release / scene["robot"]["urdf"]
    # Release URDFs use relative mesh paths (for the web viewer); RViz needs absolute file:// URIs.
    urdf = re.sub(r'filename="(?!package://|file://|https?://)([^"]+)"',
                  lambda m: f'filename="file://{(urdf_path.parent / m.group(1)).resolve()}"', urdf_path.read_text())
    tree = ET.fromstring(urdf)
    links = [lk.get("name") for lk in tree.iter("link")]
    children = {j.find("child").get("link") for j in tree.iter("joint")}
    root_link = next(lk for lk in links if lk not in children)
    scan_frame = "scan_link" if "scan_link" in links else root_link
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        ExecuteProcess(cmd=["python3", str(HERE / "cart_sim.py"), str(release),
                            "--base-frame", root_link, "--scan-frame", scan_frame], output="screen"),
        ExecuteProcess(cmd=["python3", str(HERE / "points_pub.py"), str(release),
                            "--min-opacity", LaunchConfiguration("cloud_opacity").perform(context),
                            "--crop", LaunchConfiguration("cloud_crop").perform(context),
                            "--voxel", LaunchConfiguration("voxel").perform(context)], output="screen"),
    ]


def generate_launch_description():
    gui, rviz, nav = LaunchConfiguration("gui"), LaunchConfiguration("rviz"), LaunchConfiguration("nav")
    nav2_params = [str(Path(get_package_share_directory("nav2_bringup")) / "params" / "nav2_params.yaml"),
                   str(HERE / "nav2_overrides.yaml")]
    return LaunchDescription([
        DeclareLaunchArgument("release", description="release/vN folder (reads scene.json + robot URDF)"),
        DeclareLaunchArgument("map", description="map.yaml from scripts/tools/make_map.py"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("nav", default_value="true", description="start Nav2 (planner, controller, BT)"),
        DeclareLaunchArgument("cloud_opacity", default_value="0.2", description="lower = denser /scene_points"),
        DeclareLaunchArgument("cloud_crop", default_value="4.0", description="radius (m) around origin; 0 = all"),
        DeclareLaunchArgument("voxel", default_value="0.05", description="cube size (m) of the solid /scene_voxels surface"),
        OpaqueFunction(function=setup),
        Node(package="nav2_map_server", executable="map_server", name="map_server",
             parameters=[{"yaml_filename": LaunchConfiguration("map"), "frame_id": "world"}]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_map",
             parameters=[{"autostart": True, "node_names": ["map_server"]}]),
        *[Node(package=pkg, executable=exe, name=exe, parameters=nav2_params, condition=IfCondition(nav))
          for exe, pkg in NAV2_NODES.items()],
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             parameters=[{"autostart": True, "node_names": list(NAV2_NODES)}], condition=IfCondition(nav)),
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui", condition=IfCondition(gui)),
        Node(package="joint_state_publisher", executable="joint_state_publisher", condition=UnlessCondition(gui)),
        Node(package="rosbridge_server", executable="rosbridge_websocket", parameters=[{"port": 9090}]),
        Node(package="rviz2", executable="rviz2", arguments=["-d", str(HERE / "or_twin.rviz")], condition=IfCondition(rviz)),
    ])
