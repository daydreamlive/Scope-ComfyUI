"""Generate dynamic BasePipelineConfig subclasses from parsed workflows.

Uses pydantic.create_model() to build config classes whose fields correspond
to the promoted widgets of a ComfyUI subgraph.
"""

import logging
from typing import Any, Literal

from pydantic import ConfigDict, Field, create_model

from scope.core.pipelines.base_schema import (
    BasePipelineConfig,
    ModeDefaults,
    ui_field_config,
)

from .workflow_parser import ParsedWorkflow, PromotedWidget

logger = logging.getLogger(__name__)

# Mapping from ComfyUI type strings to Python types
_COMFYUI_TYPE_MAP: dict[str, type] = {
    "STRING": str,
    "INT": int,
    "FLOAT": float,
    "BOOLEAN": bool,
}


def _make_field_for_widget(
    widget: PromotedWidget, order: int
) -> tuple[type, Any]:
    """Create a (type_annotation, FieldInfo) tuple for a promoted widget.

    Returns a tuple suitable for passing to pydantic.create_model().
    """
    field_kwargs: dict[str, Any] = {
        "description": widget.label,
        "json_schema_extra": ui_field_config(
            order=order,
            label=widget.label,
        ),
    }

    # Handle COMBO type -> Literal enum
    if widget.comfyui_type == "COMBO" and widget.combo_options:
        type_annotation = Literal[tuple(widget.combo_options)]  # type: ignore[valid-type]
        default = widget.default_value
        if default is not None and default not in widget.combo_options:
            default = widget.combo_options[0]
        field_kwargs["default"] = default if default is not None else widget.combo_options[0]
        return (type_annotation, Field(**field_kwargs))

    # Map ComfyUI type to Python type
    python_type = _COMFYUI_TYPE_MAP.get(widget.comfyui_type, str)

    # Add numeric constraints where available
    if widget.comfyui_type in ("INT", "FLOAT"):
        if widget.min_value is not None:
            field_kwargs["ge"] = widget.min_value
        if widget.max_value is not None:
            field_kwargs["le"] = widget.max_value
        if widget.step is not None:
            field_kwargs["json_schema_extra"]["step"] = widget.step

    # Set default value, coercing to the correct type
    default = widget.default_value
    if default is not None:
        try:
            default = python_type(default)
        except (ValueError, TypeError):
            default = _get_type_default(python_type)
    else:
        default = _get_type_default(python_type)
    field_kwargs["default"] = default

    return (python_type, Field(**field_kwargs))


def _get_type_default(python_type: type) -> Any:
    """Get a sensible default value for a Python type."""
    try:
        return python_type()
    except (TypeError, ValueError):
        return ""


def generate_config_class(parsed: ParsedWorkflow) -> type[BasePipelineConfig]:
    """Generate a dynamic BasePipelineConfig subclass for a parsed workflow.

    Args:
        parsed: The parsed workflow definition.

    Returns:
        A new Pydantic model class inheriting from BasePipelineConfig,
        with fields for each non-IMAGE promoted widget.
    """
    # Build field definitions for create_model
    field_definitions: dict[str, tuple[type, Any]] = {}
    has_string_widget = False

    for i, widget in enumerate(parsed.non_image_widgets):
        if widget.comfyui_type == "STRING":
            has_string_widget = True

        field_definitions[widget.name] = _make_field_for_widget(widget, order=i + 1)

    # Determine if this is a video-mode workflow (has image inputs)
    is_video_mode = parsed.subgraph.has_image_input or bool(parsed.image_input_nodes)
    is_audio = parsed.output_type == "audio"

    # Execution mode: controls how the ComfyUI workflow is executed each frame.
    # - continuous: execute every __call__ (original behavior, default for video)
    # - on_demand: execute only when params/trigger change, cache and loop output
    # - continuous_on_demand: like on_demand but pre-fetches next batch in background
    # Audio pipelines always use on_demand (generate once, cache result).
    if is_audio:
        default_execution_mode = "on_demand"
    elif is_video_mode:
        default_execution_mode = "continuous"
    else:
        default_execution_mode = "on_demand"
    field_definitions["execution_mode"] = (
        Literal["continuous", "on_demand", "continuous_on_demand"],
        Field(
            default=default_execution_mode,
            description="How the workflow is executed: continuous (every frame), on_demand (only on change), or continuous_on_demand (on_demand with background pre-fetching)",
            json_schema_extra=ui_field_config(order=-3, label="Execution Mode"),
        ),
    )

    # Manual re-generation trigger. Increment this value to force a new
    # execution even when no other parameters have changed.
    # NOTE: This integer-increment pattern is a workaround because Scope does
    # not yet support action-button UI controls. Once Scope gains a "button"
    # component, this should be replaced with a proper trigger action.
    field_definitions["generation_trigger"] = (
        int,
        Field(
            default=0,
            ge=0,
            description="Increment to force re-generation in on-demand mode",
            json_schema_extra=ui_field_config(order=-2, label="Re-generate"),
        ),
    )

    # Audio input fields: one per AUDIO subgraph input slot
    for i, audio_inp in enumerate(parsed.subgraph.audio_inputs):
        field_name = f"audio_input_{audio_inp.slot_idx}"
        label = audio_inp.name if audio_inp.name != f"input_{audio_inp.slot_idx}" else f"Audio Source {i + 1}"
        field_definitions[field_name] = (
            str,
            Field(
                default="",
                description=f"Path to audio source WAV file ({label})",
                json_schema_extra=ui_field_config(
                    order=-5 - i, label=label, component="audio_source",
                ),
            ),
        )

    # Float input fields: one per FLOAT subgraph input slot
    for i, float_inp in enumerate(parsed.subgraph.float_inputs):
        field_name = f"float_values_{float_inp.slot_idx}"
        label = float_inp.name if float_inp.name != f"input_{float_inp.slot_idx}" else f"Float Curve {i + 1}"
        field_definitions[field_name] = (
            list[float],
            Field(
                default_factory=list,
                description=f"Float curve values sampled at 25fps ({label})",
                json_schema_extra=ui_field_config(
                    order=-4 - i, label=label, component="float_curve",
                ),
            ),
        )

    # Playback FPS and prefetch are only relevant for video pipelines.
    # Audio pipelines produce a single output per generation, not frames.
    if not is_audio:
        # Playback FPS: controls how fast cached frames are served in on_demand
        # and continuous_on_demand modes. Ignored in continuous mode.
        field_definitions["playback_fps"] = (
            float,
            Field(
                default=30.0,
                ge=1.0,
                le=120.0,
                description="Frame rate for serving cached output in on_demand and continuous_on_demand modes",
                json_schema_extra=ui_field_config(order=-1, label="Playback FPS"),
            ),
        )

        # Prefetch queue depth: how many batches to pre-generate ahead in
        # continuous_on_demand mode. Only relevant in that mode.
        field_definitions["prefetch_queue_depth"] = (
            int,
            Field(
                default=1,
                ge=1,
                le=4,
                description="Number of batches to pre-generate ahead in continuous_on_demand mode",
                json_schema_extra=ui_field_config(order=0, label="Prefetch Queue Depth"),
            ),
        )

    # Create a safe class name from the workflow name
    class_name = "".join(
        word.capitalize()
        for word in parsed.workflow_name.replace("-", " ").replace("_", " ").split()
    ) + "Config"

    # Create the dynamic model
    config_class = create_model(
        class_name,
        __base__=BasePipelineConfig,
        **field_definitions,
    )

    # Override model_config to allow extra fields (Scope's pipeline manager
    # merges schema defaults with load_params, and base config fields like
    # height, width may be present but not relevant to this workflow)
    config_class.model_config = ConfigDict(extra="ignore")

    # Set ClassVars for pipeline metadata
    config_class.pipeline_id = parsed.pipeline_id
    config_class.pipeline_name = parsed.workflow_name
    config_class.pipeline_description = f"ComfyUI workflow: {parsed.workflow_name}"
    config_class.supports_prompts = has_string_widget
    config_class.output_type = parsed.output_type

    # Determine modes based on IMAGE inputs/outputs.
    # has_image_input is True when the subgraph has InputNode connections
    # with IMAGE type OR when LoadImage nodes have promoted widgets
    # (indicating runtime frame injection).
    # Audio pipelines use text mode (no video input needed).
    if is_audio:
        modes = {"text": ModeDefaults(default=True)}
    elif is_video_mode:
        modes = {"video": ModeDefaults(default=True)}
    else:
        modes = {"text": ModeDefaults(default=True)}

    config_class.modes = modes

    return config_class
