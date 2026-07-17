# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pick-and-place example scenario for the Franka robot."""

from __future__ import annotations

import math

import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.objects import Cube, DomeLight, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.robot.experimental.manipulators.examples.franka.franka import Franka
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, Vt


class FrankaPickPlace:
    """Simple Franka pick-and-place controller with a static bowl."""

    def __init__(
        self,
        events_dt: list[float] | None = None,
        robot_name: str = "",
    ) -> None:
        self.cube = None
        self.robot = None
        self.robot_name = robot_name

        self.events_dt = events_dt

        if self.events_dt is None:
            self.events_dt = [
                60,  # Phase 0: Move above cube
                40,  # Phase 1: Approach cube
                20,  # Phase 2: Close gripper
                40,  # Phase 3: Lift cube
                80,  # Phase 4: Move cube to target
                20,  # Phase 5: Open gripper
                20,  # Phase 6: Move upward
            ]

        self._event = 0
        self._step = 0

    def setup_scene(
        self,
        cube_initial_position: np.ndarray | None = None,
        cube_initial_orientation: np.ndarray | None = None,
        cube_size: np.ndarray | None = None,
        target_position: np.ndarray | None = None,
        offset: np.ndarray | None = None,
        robot_path: str = "/World/robot",
        cube_path: str = "/World/Cube",
    ) -> None:
        """Set up the robot, cube, ground, light, and bowl."""

        self.cube_initial_position = cube_initial_position
        self.cube_initial_orientation = cube_initial_orientation
        self.target_position = target_position
        self.cube_size = cube_size
        self.offset = offset

        if self.cube_size is None:
            self.cube_size = np.array(
                [0.0515, 0.0515, 0.0515],
                dtype=np.float32,
            )

        if self.cube_initial_position is None:
            self.cube_initial_position = np.array(
                [0.5, 0.0, 0.0258],
                dtype=np.float32,
            )

        if self.cube_initial_orientation is None:
            self.cube_initial_orientation = np.array(
                [1.0, 0.0, 0.0, 0.0],
                dtype=np.float32,
            )

        if self.target_position is None:
            self.target_position = np.array(
                [0.0, 0.5, 0.2],
                dtype=np.float32,
            )

        if self.offset is None:
            self.offset = np.array(
                [0.0, 0.0, 0.0],
                dtype=np.float32,
            )

        self.cube_initial_position = (
            self.cube_initial_position + self.offset
        )

        self.target_position = (
            self.target_position + self.offset
        )

        # Create Franka robot.
        self.robot = Franka(
            robot_path=robot_path,
            create_robot=True,
        )

        self.end_effector_link = self.robot.end_effector_link

        robot_position = [
            float(self.offset[0]),
            float(self.offset[1]),
            0.0,
        ]

        robot_orientation = [
            1.0,
            0.0,
            0.0,
            0.0,
        ]

        self.robot.set_world_poses(
            positions=robot_position,
            orientations=robot_orientation,
        )

        stage = stage_utils.get_current_stage()

        if stage is None:
            raise RuntimeError(
                "No valid USD stage is available."
            )

        # Create ground plane.
        if not stage.GetPrimAtPath(
            "/World/ground_plane"
        ).IsValid():
            GroundPlane(
                "/World/ground_plane"
            )

        # Create light.
        if not stage.GetPrimAtPath(
            "/World/DomeLight"
        ).IsValid():
            DomeLight(
                "/World/DomeLight"
            ).set_intensities(1000)

        # Create cube.
        cube_shape = Cube(
            paths=cube_path,
            positions=self.cube_initial_position,
            orientations=self.cube_initial_orientation,
            sizes=1.0,
            scales=self.cube_size,
            colors="blue",
        )

        GeomPrim(
            paths=cube_shape.paths,
            apply_collision_apis=True,
        )

        self.cube = RigidPrim(
            paths=cube_shape.paths
        )

        # Create bowl with visual mesh and collision geometry.
        self.create_bowl(
            bowl_path="/World/Bowl",
            position=np.array(
                [0.0, 0.5, 0.0],
                dtype=np.float32,
            ),
            outer_radius=0.12,
            inner_radius=0.10,
            height=0.07,
            bottom_thickness=0.01,
            visual_segments=48,
            collider_segments=24,
        )

    def create_bowl(
        self,
        bowl_path: str = "/World/Bowl",
        position: np.ndarray | None = None,
        outer_radius: float = 0.12,
        inner_radius: float = 0.10,
        height: float = 0.07,
        bottom_thickness: float = 0.01,
        visual_segments: int = 48,
        collider_segments: int = 24,
    ) -> None:
        """Create a static bowl with visual geometry and compound colliders.

        The visible bowl is a custom USD mesh.

        Physics collision consists of:
        - one cylinder at the bottom;
        - multiple thin cube colliders around the wall.

        The center remains open, allowing the cube to enter the bowl.
        """

        if position is None:
            position = np.array(
                [0.0, 0.5, 0.0],
                dtype=np.float32,
            )

        position = np.asarray(
            position,
            dtype=np.float32,
        )

        if position.shape != (3,):
            raise ValueError(
                "position must contain exactly three values."
            )

        if not 0.0 < inner_radius < outer_radius:
            raise ValueError(
                "Require 0 < inner_radius < outer_radius."
            )

        if not 0.0 < bottom_thickness < height:
            raise ValueError(
                "Require 0 < bottom_thickness < height."
            )

        if visual_segments < 12:
            raise ValueError(
                "visual_segments must be at least 12."
            )

        if collider_segments < 12:
            raise ValueError(
                "collider_segments must be at least 12."
            )

        stage = stage_utils.get_current_stage()

        if stage is None:
            raise RuntimeError(
                "No valid USD stage is available."
            )

        bowl_sdf_path = Sdf.Path(
            bowl_path
        )

        if stage.GetPrimAtPath(
            bowl_sdf_path
        ).IsValid():
            stage.RemovePrim(
                bowl_sdf_path
            )

        bowl_xform = UsdGeom.Xform.Define(
            stage,
            bowl_sdf_path,
        )

        bowl_xform.AddTranslateOp().Set(
            Gf.Vec3d(
                float(position[0]),
                float(position[1]),
                float(position[2]),
            )
        )

        self._create_bowl_visual_mesh(
            stage=stage,
            bowl_sdf_path=bowl_sdf_path,
            outer_radius=outer_radius,
            inner_radius=inner_radius,
            height=height,
            bottom_thickness=bottom_thickness,
            radial_segments=visual_segments,
        )

        self._create_bowl_bottom_collider(
            stage=stage,
            bowl_sdf_path=bowl_sdf_path,
            inner_radius=inner_radius,
            bottom_thickness=bottom_thickness,
        )

        self._create_bowl_wall_colliders(
            stage=stage,
            bowl_sdf_path=bowl_sdf_path,
            outer_radius=outer_radius,
            inner_radius=inner_radius,
            height=height,
            radial_segments=collider_segments,
        )

        print(
            "[GROOT Pick Place] "
            f"Bowl with colliders created at {position.tolist()}"
        )

    def _create_bowl_visual_mesh(
        self,
        stage,
        bowl_sdf_path: Sdf.Path,
        outer_radius: float,
        inner_radius: float,
        height: float,
        bottom_thickness: float,
        radial_segments: int,
    ) -> None:
        """Create the visible bowl mesh."""

        bowl_mesh = UsdGeom.Mesh.Define(
            stage,
            bowl_sdf_path.AppendChild(
                "Visual"
            ),
        )

        points: list[Gf.Vec3f] = []
        face_vertex_counts: list[int] = []
        face_vertex_indices: list[int] = []

        outer_bottom_radius = (
            outer_radius * 0.45
        )

        inner_bottom_radius = (
            inner_radius * 0.35
        )

        outer_bottom_indices: list[int] = []
        outer_top_indices: list[int] = []
        inner_bottom_indices: list[int] = []
        inner_top_indices: list[int] = []

        for segment_index in range(
            radial_segments
        ):
            angle = (
                2.0
                * math.pi
                * segment_index
                / radial_segments
            )

            cos_angle = math.cos(
                angle
            )

            sin_angle = math.sin(
                angle
            )

            outer_bottom_indices.append(
                len(points)
            )

            points.append(
                Gf.Vec3f(
                    float(
                        outer_bottom_radius
                        * cos_angle
                    ),
                    float(
                        outer_bottom_radius
                        * sin_angle
                    ),
                    0.0,
                )
            )

            outer_top_indices.append(
                len(points)
            )

            points.append(
                Gf.Vec3f(
                    float(
                        outer_radius
                        * cos_angle
                    ),
                    float(
                        outer_radius
                        * sin_angle
                    ),
                    float(height),
                )
            )

            inner_bottom_indices.append(
                len(points)
            )

            points.append(
                Gf.Vec3f(
                    float(
                        inner_bottom_radius
                        * cos_angle
                    ),
                    float(
                        inner_bottom_radius
                        * sin_angle
                    ),
                    float(bottom_thickness),
                )
            )

            inner_top_indices.append(
                len(points)
            )

            points.append(
                Gf.Vec3f(
                    float(
                        inner_radius
                        * cos_angle
                    ),
                    float(
                        inner_radius
                        * sin_angle
                    ),
                    float(height),
                )
            )

        for segment_index in range(
            radial_segments
        ):
            next_segment_index = (
                segment_index + 1
            ) % radial_segments

            # Outer wall.
            face_vertex_counts.append(4)

            face_vertex_indices.extend(
                [
                    outer_bottom_indices[
                        segment_index
                    ],
                    outer_bottom_indices[
                        next_segment_index
                    ],
                    outer_top_indices[
                        next_segment_index
                    ],
                    outer_top_indices[
                        segment_index
                    ],
                ]
            )

            # Inner wall.
            face_vertex_counts.append(4)

            face_vertex_indices.extend(
                [
                    inner_bottom_indices[
                        segment_index
                    ],
                    inner_top_indices[
                        segment_index
                    ],
                    inner_top_indices[
                        next_segment_index
                    ],
                    inner_bottom_indices[
                        next_segment_index
                    ],
                ]
            )

            # Top rim.
            face_vertex_counts.append(4)

            face_vertex_indices.extend(
                [
                    outer_top_indices[
                        segment_index
                    ],
                    outer_top_indices[
                        next_segment_index
                    ],
                    inner_top_indices[
                        next_segment_index
                    ],
                    inner_top_indices[
                        segment_index
                    ],
                ]
            )

            # Bottom thickness surface.
            face_vertex_counts.append(4)

            face_vertex_indices.extend(
                [
                    outer_bottom_indices[
                        segment_index
                    ],
                    inner_bottom_indices[
                        segment_index
                    ],
                    inner_bottom_indices[
                        next_segment_index
                    ],
                    outer_bottom_indices[
                        next_segment_index
                    ],
                ]
            )

        bowl_mesh.CreatePointsAttr(
            Vt.Vec3fArray(
                points
            )
        )

        bowl_mesh.CreateFaceVertexCountsAttr(
            Vt.IntArray(
                face_vertex_counts
            )
        )

        bowl_mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray(
                face_vertex_indices
            )
        )

        bowl_mesh.CreateSubdivisionSchemeAttr(
            UsdGeom.Tokens.none
        )

        bowl_mesh.CreateDoubleSidedAttr(
            True
        )

        bowl_mesh.CreateDisplayColorAttr(
            Vt.Vec3fArray(
                [
                    Gf.Vec3f(
                        0.90,
                        0.45,
                        0.10,
                    )
                ]
            )
        )

    def _create_bowl_bottom_collider(
        self,
        stage,
        bowl_sdf_path: Sdf.Path,
        inner_radius: float,
        bottom_thickness: float,
    ) -> None:
        """Create a static cylinder collider at the bowl bottom."""

        bottom_collider = UsdGeom.Cylinder.Define(
            stage,
            bowl_sdf_path.AppendChild(
                "BottomCollider"
            ),
        )

        bottom_collider.CreateAxisAttr(
            UsdGeom.Tokens.z
        )

        bottom_collider.CreateRadiusAttr(
            float(inner_radius)
        )

        bottom_collider.CreateHeightAttr(
            float(bottom_thickness)
        )

        bottom_collider.AddTranslateOp().Set(
            Gf.Vec3d(
                0.0,
                0.0,
                float(
                    bottom_thickness * 0.5
                ),
            )
        )

        bottom_collider.CreateVisibilityAttr(
            UsdGeom.Tokens.invisible
        )

        UsdPhysics.CollisionAPI.Apply(
            bottom_collider.GetPrim()
        )

    def _create_bowl_wall_colliders(
        self,
        stage,
        bowl_sdf_path: Sdf.Path,
        outer_radius: float,
        inner_radius: float,
        height: float,
        radial_segments: int,
    ) -> None:
        """Create multiple static box colliders around the bowl wall."""

        collider_group = UsdGeom.Xform.Define(
            stage,
            bowl_sdf_path.AppendChild(
                "WallColliders"
            ),
        )

        wall_thickness = (
            outer_radius - inner_radius
        )

        mean_radius = (
            0.5
            * (
                inner_radius
                + outer_radius
            )
        )

        segment_length = (
            2.0
            * mean_radius
            * math.tan(
                math.pi
                / radial_segments
            )
            * 1.08
        )

        for segment_index in range(
            radial_segments
        ):
            angle = (
                2.0
                * math.pi
                * segment_index
                / radial_segments
            )

            angle_degrees = math.degrees(
                angle
            )

            cos_angle = math.cos(
                angle
            )

            sin_angle = math.sin(
                angle
            )

            segment_path = (
                collider_group
                .GetPath()
                .AppendChild(
                    f"Segment_{segment_index:02d}"
                )
            )

            wall_segment = UsdGeom.Cube.Define(
                stage,
                segment_path,
            )

            wall_segment.CreateSizeAttr(
                1.0
            )

            # Cube local dimensions:
            # X = tangential length
            # Y = radial wall thickness
            # Z = bowl height
            wall_segment.AddScaleOp().Set(
                Gf.Vec3f(
                    float(segment_length),
                    float(wall_thickness),
                    float(height),
                )
            )

            wall_segment.AddRotateZOp().Set(
                float(
                    angle_degrees + 90.0
                )
            )

            wall_segment.AddTranslateOp().Set(
                Gf.Vec3d(
                    float(
                        mean_radius
                        * cos_angle
                    ),
                    float(
                        mean_radius
                        * sin_angle
                    ),
                    float(
                        height * 0.5
                    ),
                )
            )

            wall_segment.CreateVisibilityAttr(
                UsdGeom.Tokens.invisible
            )

            UsdPhysics.CollisionAPI.Apply(
                wall_segment.GetPrim()
            )

    def forward(
        self,
        ik_method: str = "damped-least-squares",
    ) -> bool:
        """Execute one step of the pick-and-place operation."""

        if self.is_done():
            return False

        goal_orientation = (
            self.robot.get_downward_orientation()
        )

        # Phase 0: Move above cube.
        if self._event == 0:
            if self._step == 0:
                prefix = (
                    f"{self.robot_name}: "
                    if self.robot_name
                    else ""
                )

                print(
                    f"{prefix}"
                    "Phase 0: Moving above cube..."
                )

            cube_position = (
                self.cube
                .get_world_poses()[0]
                .numpy()
            )

            goal_position = np.array(
                [
                    cube_position[0, 0],
                    cube_position[0, 1],
                    cube_position[0, 2] + 0.2,
                ]
            )

            self.robot.set_end_effector_pose(
                position=goal_position,
                orientation=goal_orientation,
                ik_method=ik_method,
            )

            self._step += 1

            if self._step >= self.events_dt[0]:
                self._event += 1
                self._step = 0

        # Phase 1: Approach cube.
        elif self._event == 1:
            if self._step == 0:
                prefix = (
                    f"{self.robot_name}: "
                    if self.robot_name
                    else ""
                )

                print(
                    f"{prefix}"
                    "Phase 1: Approaching cube..."
                )

            cube_position = (
                self.cube
                .get_world_poses()[0]
                .numpy()
            )

            goal_position = (
                cube_position
                + np.array(
                    [0.0, 0.0, 0.1]
                )
            )

            self.robot.set_end_effector_pose(
                position=goal_position,
                orientation=goal_orientation,
                ik_method=ik_method,
            )

            self._step += 1

            if self._step >= self.events_dt[1]:
                self._event += 1
                self._step = 0

        # Phase 2: Close gripper.
        elif self._event == 2:
            if self._step == 0:
                prefix = (
                    f"{self.robot_name}: "
                    if self.robot_name
                    else ""
                )

                print(
                    f"{prefix}"
                    "Phase 2: Closing gripper..."
                )

            self.robot.close_gripper()

            self._step += 1

            if self._step >= self.events_dt[2]:
                self._event += 1
                self._step = 0

        # Phase 3: Lift cube.
        elif self._event == 3:
            if self._step == 0:
                prefix = (
                    f"{self.robot_name}: "
                    if self.robot_name
                    else ""
                )

                print(
                    f"{prefix}"
                    "Phase 3: Lifting cube..."
                )

            (
                _,
                current_position,
                _,
            ) = self.robot.get_current_state()

            goal_position = (
                current_position
                + np.array(
                    [0.0, 0.0, 0.2]
                )
            )

            self.robot.set_end_effector_pose(
                position=goal_position,
                orientation=goal_orientation,
                ik_method=ik_method,
            )

            self._step += 1

            if self._step >= self.events_dt[3]:
                self._event += 1
                self._step = 0

        # Phase 4: Move cube to target.
        elif self._event == 4:
            if self._step == 0:
                prefix = (
                    f"{self.robot_name}: "
                    if self.robot_name
                    else ""
                )

                print(
                    f"{prefix}"
                    "Phase 4: Moving cube..."
                )

            self.robot.set_end_effector_pose(
                position=self.target_position,
                orientation=goal_orientation,
                ik_method=ik_method,
            )

            self._step += 1

            if self._step >= self.events_dt[4]:
                self._event += 1
                self._step = 0

        # Phase 5: Open gripper.
        elif self._event == 5:
            if self._step == 0:
                prefix = (
                    f"{self.robot_name}: "
                    if self.robot_name
                    else ""
                )

                print(
                    f"{prefix}"
                    "Phase 5: Opening gripper..."
                )

            self.robot.open_gripper()

            self._step += 1

            if self._step >= self.events_dt[5]:
                self._event += 1
                self._step = 0

        # Phase 6: Move upward.
        elif self._event == 6:
            if self._step == 0:
                prefix = (
                    f"{self.robot_name}: "
                    if self.robot_name
                    else ""
                )

                print(
                    f"{prefix}"
                    "Phase 6: Moving up..."
                )

            cube_position = (
                self.cube
                .get_world_poses()[0]
                .numpy()
            )

            goal_position = (
                cube_position
                + np.array(
                    [0.0, 0.0, 0.3]
                )
            )

            self.robot.set_end_effector_pose(
                position=goal_position,
                orientation=goal_orientation,
                ik_method=ik_method,
            )

            self._step += 1

            if self._step >= self.events_dt[6]:
                self._event += 1
                self._step = 0

        return True

    def is_done(self) -> bool:
        """Check whether all phases are complete."""

        return self._event >= len(
            self.events_dt
        )

    def reset(
        self,
        cube_position: np.ndarray | None = None,
        cube_orientation: np.ndarray | None = None,
    ) -> None:
        """Reset robot and cube."""

        print(
            "Resetting pick-and-place system..."
        )

        self.reset_robot()

        self.reset_cube(
            position=cube_position,
            orientation=cube_orientation,
        )

        print(
            "Pick-and-place system reset complete"
        )

    def reset_robot(self) -> None:
        """Reset the robot."""

        if self.robot is not None:
            self.robot.reset_to_default_pose()

            self._event = 0
            self._step = 0

            print(
                "Robot reset to default state"
            )

        else:
            print(
                "Warning: Franka controller "
                "not initialized, cannot reset"
            )

    def reset_cube(
        self,
        position: np.ndarray | None = None,
        orientation: np.ndarray | None = None,
    ) -> None:
        """Reset cube pose."""

        if self.cube is not None:
            reset_position = (
                position
                if position is not None
                else self.cube_initial_position
            )

            reset_orientation = (
                orientation
                if orientation is not None
                else self.cube_initial_orientation
            )

            self.cube.set_world_poses(
                positions=reset_position,
                orientations=reset_orientation,
            )

            print(
                "Cube reset to position: "
                f"{reset_position}"
            )

        else:
            print(
                "Warning: Cube not initialized, "
                "cannot reset"
            )
