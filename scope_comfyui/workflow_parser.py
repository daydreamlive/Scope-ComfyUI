"""Parse ComfyUI workflow JSON into structured dataclasses.

Handles the subgraph/promotion system: ComfyUI's frontend lets users wrap
nodes into subgraphs with explicitly promoted widgets. The workflow JSON
contains all the structural information in definitions.subgraphs[], proxyWidgets,
and widgets_values.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

# ComfyUI virtual node IDs for subgraph I/O
INPUT_NODE_ID = -10
OUTPUT_NODE_ID = -20

# ComfyUI type string constants
IMAGE_TYPE = "IMAGE"
AUDIO_TYPE = "AUDIO"
FLOAT_TYPE = "FLOAT"

# Node types that represent image inputs to be replaced at runtime
LOAD_IMAGE_NODE_TYPE = "LoadImage"


@dataclass
class ImageInputNode:
    """A LoadImage node whose output should be replaced with a runtime frame.

    When the user promotes widgets on a LoadImage node inside a subgraph,
    that signals the node should receive video frames from Scope at runtime
    rather than loading a static file from disk.
    """

    node_id: str
    label: str


@dataclass
class PromotedWidget:
    """A widget promoted from an inner node to the subgraph surface."""

    name: str
    label: str
    comfyui_type: str
    inner_node_id: str
    widget_name: str
    default_value: Any = None
    combo_options: list[str] | None = None
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None


@dataclass
class SubgraphInput:
    """An individual typed input slot on the subgraph boundary."""

    slot_idx: int
    name: str
    type: str


@dataclass
class SubgraphInfo:
    """Parsed subgraph definition from the workflow JSON."""

    id: str
    name: str
    inputs: list[dict] = field(default_factory=list)
    outputs: list[dict] = field(default_factory=list)
    nodes: list[dict] = field(default_factory=list)
    links: list[dict] = field(default_factory=list)
    has_image_input: bool = False
    has_image_output: bool = False
    has_audio_output: bool = False
    audio_inputs: list[SubgraphInput] = field(default_factory=list)
    float_inputs: list[SubgraphInput] = field(default_factory=list)

    @property
    def has_audio_input(self) -> bool:
        return len(self.audio_inputs) > 0

    @property
    def has_float_input(self) -> bool:
        return len(self.float_inputs) > 0


@dataclass
class ParsedWorkflow:
    """Complete parsed representation of a ComfyUI workflow file."""

    workflow_name: str
    pipeline_id: str
    subgraph: SubgraphInfo
    promoted_widgets: list[PromotedWidget]
    image_input_nodes: list[ImageInputNode]
    raw_workflow: dict
    output_type: Literal["video", "audio"] = "video"

    @property
    def non_image_widgets(self) -> list[PromotedWidget]:
        """Promoted widgets excluding IMAGE type (runtime frame inputs)."""
        return [w for w in self.promoted_widgets if w.comfyui_type != IMAGE_TYPE]


def _sanitize_pipeline_id(name: str) -> str:
    """Convert a workflow name to a valid pipeline ID."""
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "-", name.lower().strip())
    sanitized = re.sub(r"-+", "-", sanitized).strip("-")
    return f"comfyui/{sanitized}"


def _find_inner_node(inner_nodes: list[dict], inner_node_id: str) -> dict | None:
    """Find a node by ID within a list of inner subgraph nodes."""
    for node in inner_nodes:
        if str(node.get("id")) == str(inner_node_id):
            return node
    return None


def _find_outer_node(workflow: dict, subgraph_id: str) -> dict | None:
    """Find the outer node in the top-level graph that instantiates the subgraph."""
    nodes = workflow.get("nodes", [])
    for node in nodes:
        if node.get("type") == subgraph_id:
            return node
    return None


def _extract_subgraph_info(subgraph_def: dict) -> SubgraphInfo:
    """Extract SubgraphInfo from a raw subgraph definition."""
    inputs = subgraph_def.get("inputs", [])
    outputs = subgraph_def.get("outputs", [])

    has_image_input = any(inp.get("type") == IMAGE_TYPE for inp in inputs)
    has_image_output = any(out.get("type") == IMAGE_TYPE for out in outputs)
    has_audio_output = any(out.get("type") == AUDIO_TYPE for out in outputs)

    audio_inputs: list[SubgraphInput] = []
    float_inputs: list[SubgraphInput] = []
    for slot_idx, inp in enumerate(inputs):
        inp_type = inp.get("type", "")
        inp_name = inp.get("label") or inp.get("name", f"input_{slot_idx}")
        if inp_type == AUDIO_TYPE:
            audio_inputs.append(SubgraphInput(slot_idx=slot_idx, name=inp_name, type=inp_type))
        elif inp_type == FLOAT_TYPE:
            float_inputs.append(SubgraphInput(slot_idx=slot_idx, name=inp_name, type=inp_type))

    return SubgraphInfo(
        id=subgraph_def.get("id", ""),
        name=subgraph_def.get("name", "Untitled"),
        inputs=inputs,
        outputs=outputs,
        nodes=subgraph_def.get("nodes", []),
        links=subgraph_def.get("links", []),
        has_image_input=has_image_input,
        has_image_output=has_image_output,
        has_audio_output=has_audio_output,
        audio_inputs=audio_inputs,
        float_inputs=float_inputs,
    )


def _resolve_widget_type_from_inputs(
    subgraph_inputs: list[dict], inner_node_id: str, widget_name: str
) -> dict[str, Any] | None:
    """Try to resolve widget type info from subgraph input definitions.

    Subgraph inputs that are routed through InputNode have type info in the
    inputs array.  Matches against both the ``widget_name`` and ``name``
    fields since ComfyUI workflow JSON uses ``name`` for the input identifier.
    """
    for inp in subgraph_inputs:
        # Match by widget_name (if present) or by name
        if inp.get("widget_name") == widget_name or inp.get("name") == widget_name:
            inp_type = inp.get("type", "STRING")
            # Only return primitive/widget types; skip connection-only types
            # like IMAGE, AUDIO, FLOAT (as connection), MODEL, etc.
            # For subgraph-level widgets (inner_node_id "-1"), the subgraph
            # input type IS the widget type.
            return {
                "type": inp_type,
                "combo_options": inp.get("options", {}).get("values"),
            }
    return None


def _resolve_widget_type_from_node_workflow_inputs(
    inner_nodes: list[dict], inner_node_id: str, widget_name: str
) -> dict[str, Any] | None:
    """Try to resolve widget type from the inner node's inputs array in the workflow JSON.

    Connected widget inputs in the workflow JSON include type information
    (e.g. ``"type": "INT"``) even when ComfyUI node class definitions are
    not available.  This serves as a fallback between subgraph input matching
    and ComfyUI node def resolution.
    """
    target_node = _find_inner_node(inner_nodes, inner_node_id)
    if target_node is None:
        return None

    for inp in target_node.get("inputs", []):
        if inp.get("name") == widget_name:
            node_type = inp.get("type")
            if node_type and node_type in ("INT", "FLOAT", "STRING", "BOOLEAN"):
                return {"type": node_type}
    return None


def _resolve_widget_type_from_node_defs(
    inner_nodes: list[dict], inner_node_id: str, widget_name: str
) -> dict[str, Any] | None:
    """Try to resolve widget type info from ComfyUI node class definitions.

    Falls back to consulting NODE_CLASS_MAPPINGS if available at parse time.
    """
    # First, check if we can find the node's class_type in the inner nodes
    target_node = _find_inner_node(inner_nodes, inner_node_id)
    if target_node is None:
        return None

    class_type = target_node.get("type")
    if not class_type:
        return None

    try:
        from comfy.nodes_context import get_nodes

        node_class = get_nodes().NODE_CLASS_MAPPINGS.get(class_type)
        if node_class is None:
            return None

        input_types = node_class.INPUT_TYPES()
        # Check required and optional inputs
        for category in ("required", "optional"):
            inputs = input_types.get(category, {})
            if widget_name in inputs:
                type_def = inputs[widget_name]
                if isinstance(type_def, tuple) and len(type_def) >= 1:
                    type_info = type_def[0]
                    config = type_def[1] if len(type_def) > 1 else {}
                    if isinstance(config, dict):
                        result: dict[str, Any] = {}
                        # type_info can be a list (COMBO), a string type name,
                        # or a class
                        if isinstance(type_info, list):
                            result["type"] = "COMBO"
                            result["combo_options"] = type_info
                        elif isinstance(type_info, str):
                            result["type"] = type_info
                        else:
                            result["type"] = "STRING"
                        result["min_value"] = config.get("min")
                        result["max_value"] = config.get("max")
                        result["step"] = config.get("step")
                        result["default"] = config.get("default")
                        return result
    except ImportError:
        logger.debug("ComfyUI not available for node type resolution")
    except Exception:
        logger.debug(
            "Failed to resolve widget type from node defs for %s.%s",
            inner_node_id,
            widget_name,
            exc_info=True,
        )

    return None


def _resolve_inner_node_default(
    inner_nodes: list[dict], inner_node_id: str, widget_name: str
) -> Any | None:
    """Try to resolve a widget's default value from the inner node's widgets_values.

    When the outer node's widgets_values is empty (common for freshly exported
    workflows), the inner node still holds the values the user set in the
    ComfyUI editor. This function maps widget_name to the correct positional
    index in the inner node's widgets_values array using the same widget
    ordering logic as flatten._get_widget_names_for_node().
    """
    target_node = _find_inner_node(inner_nodes, inner_node_id)
    if target_node is None:
        return None

    widgets_values = target_node.get("widgets_values")
    if not widgets_values:
        return None

    class_type = target_node.get("type")
    if not class_type:
        return None

    from .flatten import _get_widget_names_for_node

    widget_names = _get_widget_names_for_node(class_type)
    if widget_names is None:
        return None

    if widget_name in widget_names:
        idx = widget_names.index(widget_name)
        if idx < len(widgets_values):
            return widgets_values[idx]

    return None


def _extract_promoted_widgets(
    outer_node: dict, subgraph: SubgraphInfo
) -> list[PromotedWidget]:
    """Extract promoted widgets from the outer node's proxyWidgets.

    proxyWidgets is an array where each entry is [inner_node_id, widget_name].
    The outer node's widgets_values provides the default values in positional
    correspondence.
    """
    proxy_widgets = outer_node.get("properties", {}).get("proxyWidgets", [])
    widgets_values = outer_node.get("widgets_values", [])

    if not proxy_widgets:
        return []

    promoted = []
    for i, proxy in enumerate(proxy_widgets):
        if not isinstance(proxy, list) or len(proxy) < 2:
            logger.warning("Skipping malformed proxyWidget at index %d: %s", i, proxy)
            continue

        inner_node_id = str(proxy[0])
        widget_name = str(proxy[1])

        # Get default value from widgets_values (positional).
        # The outer node may have an empty widgets_values array, so fall
        # back to the value stored on the inner node in the subgraph.
        default_value = widgets_values[i] if i < len(widgets_values) else None
        if default_value is None:
            default_value = _resolve_inner_node_default(
                subgraph.nodes, inner_node_id, widget_name
            )

        # Try to resolve widget type through a chain of strategies:
        # 1. Subgraph input definitions (for subgraph-level widgets)
        # 2. ComfyUI node class definitions (most authoritative)
        # 3. Inner node's inputs array in the workflow JSON (fallback)
        # 4. Infer from default value (last resort)
        type_info = _resolve_widget_type_from_inputs(
            subgraph.inputs, inner_node_id, widget_name
        )
        if type_info is None:
            type_info = _resolve_widget_type_from_node_defs(
                subgraph.nodes, inner_node_id, widget_name
            )
        if type_info is None:
            type_info = _resolve_widget_type_from_node_workflow_inputs(
                subgraph.nodes, inner_node_id, widget_name
            )
        if type_info is None:
            # Infer type from default value as last resort
            type_info = _infer_type_from_value(default_value)

        comfyui_type = type_info.get("type", "STRING")

        # Build a user-friendly label
        label = widget_name.replace("_", " ").title()

        widget = PromotedWidget(
            name=widget_name,
            label=label,
            comfyui_type=comfyui_type,
            inner_node_id=inner_node_id,
            widget_name=widget_name,
            default_value=default_value,
            combo_options=type_info.get("combo_options"),
            min_value=type_info.get("min_value"),
            max_value=type_info.get("max_value"),
            step=type_info.get("step"),
        )

        # Use node def default if widgets_values didn't provide one
        if widget.default_value is None and type_info.get("default") is not None:
            widget.default_value = type_info["default"]

        promoted.append(widget)

    return promoted


def _infer_type_from_value(value: Any) -> dict[str, Any]:
    """Infer ComfyUI type from a Python value as a fallback.

    Note: JSON does not distinguish between int and float for whole numbers
    (``1`` vs ``1.0``), so Python's ``json.loads`` yields ``int`` for both.
    When the value is an ``int``, this function returns ``"INT"`` which may
    be incorrect for FLOAT widgets whose saved value happened to be a whole
    number.  Callers should prefer authoritative type sources (node defs,
    subgraph inputs) over this heuristic.
    """
    if isinstance(value, bool):
        return {"type": "BOOLEAN"}
    if isinstance(value, int):
        return {"type": "INT"}
    if isinstance(value, float):
        return {"type": "FLOAT"}
    if isinstance(value, str):
        return {"type": "STRING"}
    if isinstance(value, list):
        return {"type": "COMBO", "combo_options": value}
    if value is None:
        logger.debug(
            "Cannot infer widget type from None value; defaulting to STRING"
        )
    return {"type": "STRING"}


def parse_workflow(workflow_path: Path) -> ParsedWorkflow:
    """Parse a ComfyUI workflow JSON file into a ParsedWorkflow.

    Args:
        workflow_path: Path to the workflow JSON file.

    Returns:
        ParsedWorkflow with subgraph info and promoted widgets.

    Raises:
        ValueError: If the workflow has no subgraph definitions.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    with open(workflow_path) as f:
        workflow = json.load(f)

    # Get subgraph definitions
    definitions = workflow.get("definitions", {})
    subgraphs = definitions.get("subgraphs", [])
    if not subgraphs:
        raise ValueError(
            f"Workflow {workflow_path.name} has no subgraph definitions. "
            "Wrap nodes in a subgraph and promote widgets before exporting."
        )

    # v1: use the first subgraph
    subgraph_def = subgraphs[0]
    subgraph = _extract_subgraph_info(subgraph_def)

    # Find the outer node that instantiates this subgraph
    outer_node = _find_outer_node(workflow, subgraph.id)

    all_promoted: list[PromotedWidget] = []
    if outer_node is not None:
        all_promoted = _extract_promoted_widgets(outer_node, subgraph)
    else:
        logger.warning(
            "No outer node found for subgraph %s in %s. "
            "Widget defaults will not be available.",
            subgraph.id,
            workflow_path.name,
        )

    # Identify LoadImage inner nodes -- these are runtime image inputs,
    # not user-configurable parameters.
    load_image_node_ids: set[str] = set()
    for node in subgraph.nodes:
        if node.get("type") == LOAD_IMAGE_NODE_TYPE:
            load_image_node_ids.add(str(node.get("id", "")))

    # Split promoted widgets: LoadImage widgets become image_input_nodes,
    # everything else stays as user-facing promoted_widgets.
    image_input_nodes: list[ImageInputNode] = []
    promoted_widgets: list[PromotedWidget] = []
    seen_image_nodes: set[str] = set()

    for widget in all_promoted:
        if widget.inner_node_id in load_image_node_ids:
            if widget.inner_node_id not in seen_image_nodes:
                image_input_nodes.append(
                    ImageInputNode(
                        node_id=widget.inner_node_id,
                        label=widget.label,
                    )
                )
                seen_image_nodes.add(widget.inner_node_id)
        else:
            promoted_widgets.append(widget)

    # LoadImage nodes with promoted widgets indicate runtime image inputs
    if image_input_nodes:
        subgraph.has_image_input = True

    # Derive workflow name from subgraph name or filename
    workflow_name = subgraph.name
    if workflow_name == "Untitled":
        workflow_name = workflow_path.stem

    pipeline_id = _sanitize_pipeline_id(workflow_name)

    # Determine output type from subgraph outputs
    output_type: Literal["video", "audio"] = (
        "audio" if subgraph.has_audio_output else "video"
    )

    return ParsedWorkflow(
        workflow_name=workflow_name,
        pipeline_id=pipeline_id,
        subgraph=subgraph,
        promoted_widgets=promoted_widgets,
        image_input_nodes=image_input_nodes,
        raw_workflow=workflow,
        output_type=output_type,
    )
