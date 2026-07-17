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

"""GROOT pick-and-place interactive example extension."""

from __future__ import annotations

import asyncio
import os

import omni.ext
import omni.ui as ui

from isaacsim.examples.base.base_sample_extension_experimental import BaseSampleUITemplate
from isaacsim.examples.browser import get_instance as get_browser_instance
from isaacsim.gui.components.ui_utils import btn_builder
from isaacsim.robot.experimental.manipulators.examples.interactive.groot_pick_place.groot_pick_place_example import (
    GrootPickPlaceInteractive,
)


class GrootPickPlaceExtension(omni.ext.IExt):
    """Extension for the custom GROOT pick-and-place example."""

    def on_startup(self, ext_id: str) -> None:
        """Initialize and register the GROOT Pick Place example."""
        self.example_name = "GROOT Pick Place"
        self.category = "Manipulation"

        ui_kwargs = {
            "ext_id": ext_id,
            "file_path": os.path.abspath(__file__),
            "title": "GROOT Pick Place",
            "overview": (
                "This sample demonstrates a custom pick-and-place sequence "
                "for the SO-100 robotic arm."
            ),
            "sample": GrootPickPlaceInteractive(),
        }

        self.ui_handle = GrootPickPlaceUI(**ui_kwargs)

        get_browser_instance().register_example(
            name=self.example_name,
            ui_hook=self.ui_handle.build_ui,
            category=self.category,
        )

        print("[GROOT Pick Place] Example registered.")

    def on_shutdown(self) -> None:
        """Deregister the GROOT Pick Place example."""
        get_browser_instance().deregister_example(
            name=self.example_name,
            category=self.category,
        )

        self.ui_handle = None
        print("[GROOT Pick Place] Example deregistered.")


class GrootPickPlaceUI(BaseSampleUITemplate):
    """User interface for the GROOT pick-and-place example."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.task_ui_elements: dict[str, object] = {}

    def build_extra_frames(self) -> None:
        """Build the task-control frame."""
        extra_stacks = self.get_extra_frames_handle()

        with extra_stacks:
            with ui.CollapsableFrame(
                title="Task Control",
                width=ui.Fraction(0.33),
                height=0,
                visible=True,
                collapsed=False,
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_ON,
            ):
                self.build_task_controls_ui()

    def build_task_controls_ui(self) -> None:
        """Build the custom task controls."""
        with ui.VStack(spacing=5):
            pick_place_dict = {
                "label": "Start Pick Place",
                "type": "button",
                "text": "Start Pick Place",
                "tooltip": "Execute the custom SO-100 pick-and-place sequence",
                "on_clicked_fn": self._on_pick_place_button_event,
            }

            self.task_ui_elements["Start Pick Place"] = btn_builder(
                **pick_place_dict
            )

            with ui.HStack():
                ui.Label("Status:", width=60)
                self.task_ui_elements["Status"] = ui.Label(
                    "Ready",
                    width=240,
                )

            ui.Separator(height=5)

            with ui.CollapsableFrame(
                title="Information",
                collapsed=True,
            ):
                with ui.VStack(spacing=3):
                    ui.Label("This example demonstrates:", word_wrap=True)
                    ui.Label("• Custom SO-100 robot control", word_wrap=True)
                    ui.Label("• Ball pick-and-place operation", word_wrap=True)
                    ui.Label("• Ball placement into a bowl", word_wrap=True)
                    ui.Label("• Custom joint-position sequence", word_wrap=True)

            self.task_ui_elements["Start Pick Place"].enabled = False

    def _on_pick_place_button_event(self) -> None:
        """Start the pick-and-place sequence."""
        self._update_status("Executing pick-and-place...")
        self.task_ui_elements["Start Pick Place"].enabled = False

        asyncio.ensure_future(self._execute_pick_place_async())

    async def _execute_pick_place_async(self) -> None:
        """Execute the task and update the UI."""
        try:
            await self.sample.execute_pick_place_async()
            self._update_status("Pick-and-place completed")

        except Exception as error:
            self._update_status(f"Error: {error}")
            print(
                "[GROOT Pick Place] Execution failed: "
                f"{type(error).__name__}: {error}"
            )

        finally:
            self.task_ui_elements["Start Pick Place"].enabled = True

    def _update_status(self, message: str) -> None:
        """Update the status label."""
        status_label = self.task_ui_elements.get("Status")

        if status_label is not None:
            status_label.text = message

        print(f"[GROOT Pick Place] Status: {message}")

    def post_reset_button_event(self) -> None:
        """Handle completion of the Reset operation."""
        self.task_ui_elements["Start Pick Place"].enabled = True
        self._update_status("Ready")

    def post_load_button_event(self) -> None:
        """Handle completion of the Load operation."""
        self.task_ui_elements["Start Pick Place"].enabled = True
        self._update_status("Scene loaded - ready to start")

    def post_clear_button_event(self) -> None:
        """Handle completion of the Clear operation."""
        self.task_ui_elements["Start Pick Place"].enabled = False
        self._update_status("Scene cleared")
