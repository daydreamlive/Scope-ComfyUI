"""Flatten a ComfyUI subgraph into the prompt dict format for execution.

Converts a subgraph definition plus runtime widget values into the flat
{node_id: {class_type, inputs}} dictionary that ComfyUI's PromptExecutor
accepts.

The subgraph's inner nodes are prefixed to avoid ID collisions, virtual
InputNode (-10) and OutputNode (-20) are resolved into direct connections,
and promoted widget values are injected into their target inner nodes.

For efficiency in real-time pipelines, the static graph structure is built
once via build_prompt_template() and reused across frames. Only dynamic
values (widget overrides, image inputs) are patched per call via
render_prompt().
"""

import copy
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

import torch

from .tensor_bridge import store_tensor
from .workflow_parser import (
    AUDIO_TYPE,
    FLOAT_TYPE,
    IMAGE_TYPE,
    INPUT_NODE_ID,
    OUTPUT_NODE_ID,
    ParsedWorkflow,
)

logger = logging.getLogger(__name__)

# Prefix for inner node IDs to avoid collisions with other subgraphs
_NODE_PREFIX = "sg0_"

# Known widget type names (primitive types rendered as widgets in the UI).
_WIDGET_TYPE_NAMES = frozenset({"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"})

# Seed widget names that get an automatic "control_after_generate" dropdown
# injected by the ComfyUI frontend.  This occupies one widgets_values slot
# but is not a real node input.
_SEED_WIDGET_NAMES = frozenset({"seed", "noise_seed"})

# Module-level cache for widget name lookups (keyed by class_type).
# Node class definitions don't change at runtime, so results are valid
# for the lifetime of the process.
_widget_names_cache: dict[str, list[str | None] | None] = {}


def _prefix_id(node_id: str | int) -> str:
    """Prefix an inner node ID for the flat prompt."""
    return f"{_NODE_PREFIX}{node_id}"


def _get_widget_names_for_node(class_type: str) -> list[str | None] | None:
    """Get an ordered list of widget input names for a ComfyUI node class.

    Each entry corresponds to one position in the node's ``widgets_values``
    array from the workflow JSON.  Entries are ``None`` for frontend-injected
    widgets (e.g. ``control_after_generate``) that don't map to real inputs.

    Only widget-type inputs (INT, FLOAT, STRING, BOOLEAN, COMBO) are included.
    Link-only types (MODEL, CONDITIONING, LATENT, IMAGE, etc.) are skipped
    since they never appear in ``widgets_values``.

    Returns ``None`` if the node class is not available.
    """
    if class_type in _widget_names_cache:
        return _widget_names_cache[class_type]

    result = None
    try:
        from comfy.nodes_context import get_nodes

        node_class = get_nodes().NODE_CLASS_MAPPINGS.get(class_type)
        if node_class is not None:
            input_types = node_class.INPUT_TYPES()
            names: list[str | None] = []
            for category in ("required", "optional"):
                for name, type_def in input_types.get(category, {}).items():
                    if not isinstance(type_def, tuple) or len(type_def) < 1:
                        continue
                    type_info = type_def[0]
                    is_widget = isinstance(type_info, list) or (
                        isinstance(type_info, str)
                        and type_info in _WIDGET_TYPE_NAMES
                    )
                    if is_widget:
                        names.append(name)
                        # The ComfyUI frontend injects a control_after_generate
                        # dropdown after seed widgets; it occupies one slot in
                        # widgets_values but is not a real input.
                        if name in _SEED_WIDGET_NAMES:
                            names.append(None)
            result = names
    except ImportError:
        pass
    except Exception:
        logger.debug(
            "Failed to get widget names for %s", class_type, exc_info=True
        )

    _widget_names_cache[class_type] = result
    return result


def _build_link_map(links: list) -> dict[int, dict]:
    """Build a map of link_id -> link info from the links array.

    Handles both formats:
    - Array: [link_id, source_node_id, source_slot, target_node_id, target_slot, type]
    - Object: {id, origin_id, origin_slot, target_id, target_slot, type}
    """
    link_map: dict[int, dict] = {}
    for link in links:
        if isinstance(link, list) and len(link) >= 6:
            link_map[link[0]] = {
                "id": link[0],
                "source_node": str(link[1]),
                "source_slot": link[2],
                "target_node": str(link[3]),
                "target_slot": link[4],
                "type": link[5],
            }
        elif isinstance(link, dict):
            link_id = link["id"]
            link_map[link_id] = {
                "id": link_id,
                "source_node": str(link["origin_id"]),
                "source_slot": link["origin_slot"],
                "target_node": str(link["target_id"]),
                "target_slot": link["target_slot"],
                "type": link.get("type"),
            }
    return link_map


# Node types that are pure pass-through (one input, fan-out outputs).
# These are eliminated during flattening by rewiring links to bypass them.
_PASSTHROUGH_NODE_TYPES = frozenset({"Reroute"})


def _resolve_passthrough_nodes(
    nodes: list[dict],
    link_map: dict[int, dict],
) -> set[str]:
    """Rewire links in *link_map* to bypass Reroute (pass-through) nodes.

    For each pass-through node, finds its single incoming link and updates
    all outgoing links so their source points to the real upstream node.
    Handles chains of pass-through nodes by resolving recursively.

    Returns the set of node ID strings that should be skipped when building
    the flat prompt.
    """
    # Build node-id -> node dict for quick lookup
    node_by_id: dict[str, dict] = {}
    passthrough_ids: set[str] = set()
    for node in nodes:
        nid = str(node.get("id", ""))
        node_by_id[nid] = node
        if node.get("type", "") in _PASSTHROUGH_NODE_TYPES:
            passthrough_ids.add(nid)

    if not passthrough_ids:
        return set()

    # For each passthrough node, find its incoming source (node_id, slot).
    # Then update all links that originate from the passthrough to use
    # the real source instead.
    def _find_real_source(
        nid: str, visited: set[str] | None = None
    ) -> tuple[str, int] | None:
        """Follow passthrough chain to the real upstream source."""
        if visited is None:
            visited = set()
        if nid in visited:
            return None  # cycle guard
        visited.add(nid)

        # Find the link targeting this passthrough node
        for link in link_map.values():
            if link["target_node"] == nid:
                src = link["source_node"]
                if src in passthrough_ids:
                    return _find_real_source(src, visited)
                return (src, link["source_slot"])
        return None

    for pt_id in passthrough_ids:
        source = _find_real_source(pt_id)
        if source is None:
            continue
        real_source_node, real_source_slot = source

        # Rewire all links that originate from this passthrough
        for link in link_map.values():
            if link["source_node"] == pt_id:
                link["source_node"] = real_source_node
                link["source_slot"] = real_source_slot

    return passthrough_ids


def _resolve_output_node(
    flat: dict[str, dict],
    link_map: dict[int, dict],
    parsed: ParsedWorkflow,
) -> str:
    """Determine which node produces the final output.

    May add a ScopeTensorOutput or ScopeTensorAudioOutput wrapper node to
    ``flat`` if the source output node is not already a ComfyUI OUTPUT_NODE.
    """
    source_output_node_id: str | None = None
    source_output_slot: int = 0
    output_link_type: str | None = None
    for link_info in link_map.values():
        if int(link_info["target_node"]) == OUTPUT_NODE_ID:
            source_output_node_id = _prefix_id(link_info["source_node"])
            source_output_slot = link_info["source_slot"]
            output_link_type = link_info.get("type")
            break

    if source_output_node_id is None:
        raise ValueError(
            f"Workflow {parsed.workflow_name!r} has no OutputNode (-20) "
            f"connection. Please expose an IMAGE or AUDIO output in the workflow."
        )

    source_class_type = flat[source_output_node_id]["class_type"]
    try:
        from comfy.nodes_context import get_nodes

        node_cls = get_nodes().NODE_CLASS_MAPPINGS.get(source_class_type)
        is_output = (
            node_cls is not None
            and getattr(node_cls, "OUTPUT_NODE", False)
        )
    except Exception:
        is_output = False

    if is_output:
        return source_output_node_id

    # Choose the appropriate output wrapper based on link type
    if output_link_type is not None:
        is_audio = output_link_type == AUDIO_TYPE
    else:
        is_audio = parsed.output_type == "audio"

    output_id = _prefix_id("_scope_output")
    if is_audio:
        flat[output_id] = {
            "class_type": "ScopeTensorAudioOutput",
            "inputs": {
                "audio": [source_output_node_id, source_output_slot],
            },
        }
    else:
        flat[output_id] = {
            "class_type": "ScopeTensorOutput",
            "inputs": {
                "images": [source_output_node_id, source_output_slot],
            },
        }
    return output_id


@dataclass
class PromptTemplate:
    """Pre-computed static prompt structure for a ComfyUI workflow.

    Built once per pipeline instance. Contains the full graph wiring with
    default widget values. Per-frame, deep-copy ``base_prompt`` and patch
    in runtime values via render_prompt().
    """

    base_prompt: dict[str, dict]
    output_node_id: str

    # InputNode IMAGE connections: (slot_idx, synthetic_tensor_node_prefixed_id).
    # The synthetic ScopeTensorImage nodes exist in base_prompt with placeholder IDs.
    image_ref_nodes: list[tuple[int, str]] = field(default_factory=list)

    # InputNode AUDIO connections: (slot_idx, synthetic_tensor_node_prefixed_id).
    audio_ref_nodes: list[tuple[int, str]] = field(default_factory=list)

    # InputNode FLOAT connections: (slot_idx, synthetic_tensor_node_prefixed_id).
    float_ref_nodes: list[tuple[int, str]] = field(default_factory=list)

    # InputNode non-IMAGE connections: (slot_idx, target_prefixed_id, input_name).
    # These inputs are not set in the template; render_prompt injects values
    # from widget_values if available.
    value_ref_connections: list[tuple[int, str, str]] = field(default_factory=list)

    # Subgraph input name -> slot index mapping for resolving InputNode values.
    input_name_to_slot: dict[str, int] = field(default_factory=dict)

    # Prefixed IDs of ScopeTensorImage nodes that serve as runtime image inputs
    # (from the promoted-widget image input path).
    runtime_image_node_ids: list[str] = field(default_factory=list)


def build_prompt_template(parsed: ParsedWorkflow) -> PromptTemplate:
    """Build the static prompt structure for a parsed workflow.

    Resolves all graph wiring, node class input mappings, widget defaults,
    and output node selection once. The returned template is reused across
    calls via render_prompt().
    """
    subgraph = parsed.subgraph
    link_map = _build_link_map(subgraph.links)

    # Eliminate pass-through nodes (e.g. Reroute) by rewiring links
    skip_ids = _resolve_passthrough_nodes(subgraph.nodes, link_map)

    flat: dict[str, dict] = {}

    # Metadata for runtime patching
    image_ref_nodes: list[tuple[int, str]] = []
    audio_ref_nodes: list[tuple[int, str]] = []
    float_ref_nodes: list[tuple[int, str]] = []
    value_ref_connections: list[tuple[int, str, str]] = []

    # Build subgraph input name/type mappings
    input_name_to_slot: dict[str, int] = {}
    input_slot_types: dict[int, str] = {}
    for slot_idx, inp in enumerate(subgraph.inputs):
        input_name_to_slot[inp.get("name", "")] = slot_idx
        input_slot_types[slot_idx] = inp.get("type", "")

    # Process inner nodes (skip virtual InputNode, OutputNode, and passthrough)
    for node in subgraph.nodes:
        node_id = str(node.get("id", ""))
        int_id = node.get("id")

        if int_id == INPUT_NODE_ID or int_id == OUTPUT_NODE_ID:
            continue

        if node_id in skip_ids:
            continue

        class_type = node.get("type", "")
        prefixed_id = _prefix_id(node_id)

        node_inputs: dict[str, Any] = {}

        # Process input connections from links
        node_input_links = node.get("inputs", [])
        for slot_idx, input_def in enumerate(node_input_links):
            link_id = input_def.get("link")
            input_name = input_def.get("name", f"input_{slot_idx}")

            if link_id is not None and link_id in link_map:
                link = link_map[link_id]
                source_node = link["source_node"]
                source_slot = link["source_slot"]

                if int(source_node) == INPUT_NODE_ID:
                    slot_type = input_slot_types.get(source_slot)
                    if slot_type == IMAGE_TYPE:
                        # Create synthetic ScopeTensorImage node (placeholder ID)
                        tensor_node_id = _prefix_id(f"tensor_img_{source_slot}")
                        flat[tensor_node_id] = {
                            "class_type": "ScopeTensorImage",
                            "inputs": {"tensor_id": ""},
                        }
                        node_inputs[input_name] = [tensor_node_id, 0]
                        image_ref_nodes.append((source_slot, tensor_node_id))
                    elif slot_type == AUDIO_TYPE:
                        # Create synthetic ScopeTensorAudioInput node
                        tensor_node_id = _prefix_id(f"tensor_audio_{source_slot}")
                        flat[tensor_node_id] = {
                            "class_type": "ScopeTensorAudioInput",
                            "inputs": {"tensor_id": ""},
                        }
                        node_inputs[input_name] = [tensor_node_id, 0]
                        audio_ref_nodes.append((source_slot, tensor_node_id))
                    elif slot_type == FLOAT_TYPE:
                        # Create synthetic ScopeFloatInput node
                        tensor_node_id = _prefix_id(f"tensor_float_{source_slot}")
                        flat[tensor_node_id] = {
                            "class_type": "ScopeFloatInput",
                            "inputs": {"tensor_id": ""},
                        }
                        node_inputs[input_name] = [tensor_node_id, 0]
                        float_ref_nodes.append((source_slot, tensor_node_id))
                    else:
                        # Defer to render_prompt; don't set here so widget
                        # defaults from the node definition can fill in.
                        value_ref_connections.append(
                            (source_slot, prefixed_id, input_name)
                        )
                else:
                    node_inputs[input_name] = [
                        _prefix_id(source_node),
                        source_slot,
                    ]

        # Map widget values from the workflow JSON to their input names.
        # widgets_values stores values for all widget-type inputs in
        # INPUT_TYPES order, including "converted widgets" (widgets that
        # were rewired as link connections in the ComfyUI editor).  We
        # map by widget type rather than using an offset from connected
        # inputs, since the offset approach breaks for converted widgets.
        widgets_values = node.get("widgets_values", [])
        if widgets_values:
            widget_names = _get_widget_names_for_node(class_type)
            if widget_names is not None:
                for w_idx, w_val in enumerate(widgets_values):
                    if w_idx >= len(widget_names):
                        break
                    name = widget_names[w_idx]
                    if name is not None and name not in node_inputs:
                        node_inputs[name] = w_val

        flat[prefixed_id] = {
            "class_type": class_type,
            "inputs": node_inputs,
        }

    # Inject default promoted widget values into the template
    for widget in parsed.non_image_widgets:
        target_id = _prefix_id(widget.inner_node_id)
        if target_id in flat:
            flat[target_id]["inputs"][widget.widget_name] = widget.default_value

    # Resolve output node (may add a PreviewImage node to flat)
    output_node_id = _resolve_output_node(flat, link_map, parsed)

    # Transform LoadImage nodes used as runtime image inputs to ScopeTensorImage
    runtime_image_node_ids: list[str] = []
    for img_node in parsed.image_input_nodes:
        prefixed_id = _prefix_id(img_node.node_id)
        if prefixed_id in flat:
            flat[prefixed_id] = {
                "class_type": "ScopeTensorImage",
                "inputs": {"tensor_id": ""},
            }
            runtime_image_node_ids.append(prefixed_id)

    return PromptTemplate(
        base_prompt=flat,
        output_node_id=output_node_id,
        image_ref_nodes=image_ref_nodes,
        audio_ref_nodes=audio_ref_nodes,
        float_ref_nodes=float_ref_nodes,
        value_ref_connections=value_ref_connections,
        input_name_to_slot=input_name_to_slot,
        runtime_image_node_ids=runtime_image_node_ids,
    )


def render_prompt(
    template: PromptTemplate,
    parsed: ParsedWorkflow,
    widget_values: dict[str, Any],
    input_images: dict[str, torch.Tensor] | None = None,
    input_audio: dict | None = None,
    input_floats: list[float] | None = None,
) -> tuple[dict[str, dict], str, list[str]]:
    """Apply runtime values to a pre-built prompt template.

    Deep-copies the template's base prompt and patches in:
    - Promoted widget overrides
    - InputNode connection values
    - Runtime image, audio, and float inputs via the in-memory tensor registry

    Args:
        template: Pre-built prompt template from build_prompt_template().
        parsed: The parsed workflow (for promoted widget metadata).
        widget_values: Runtime values for promoted widgets, keyed by name.
        input_images: Optional mapping of input name -> image tensor (H, W, C).
        input_audio: Optional audio dict {"waveform": Tensor, "sample_rate": int}.
        input_floats: Optional float values list for curve injection.

    Returns:
        Tuple of (flat_prompt_dict, output_node_id, tensor_ids). The
        tensor_ids list contains registry keys that should be cleaned up
        after execution completes.
    """
    flat = copy.deepcopy(template.base_prompt)
    tensor_ids: list[str] = []

    # Patch promoted widget values
    for widget in parsed.non_image_widgets:
        target_id = _prefix_id(widget.inner_node_id)
        value = widget_values.get(widget.name, widget.default_value)
        if target_id in flat:
            flat[target_id]["inputs"][widget.widget_name] = value

    # Patch InputNode IMAGE connections (synthetic ScopeTensorImage nodes)
    if input_images and template.image_ref_nodes:
        img_tensor = next(iter(input_images.values()))
        for _slot_idx, tensor_node_id in template.image_ref_nodes:
            tid = uuid.uuid4().hex
            store_tensor(tid, img_tensor)
            tensor_ids.append(tid)
            flat[tensor_node_id]["inputs"]["tensor_id"] = tid

    # Patch InputNode AUDIO connections (synthetic ScopeTensorAudioInput nodes)
    if input_audio and template.audio_ref_nodes:
        for _slot_idx, tensor_node_id in template.audio_ref_nodes:
            tid = uuid.uuid4().hex
            store_tensor(tid, input_audio)
            tensor_ids.append(tid)
            flat[tensor_node_id]["inputs"]["tensor_id"] = tid

    # Patch InputNode FLOAT connections (synthetic ScopeFloatInput nodes)
    if input_floats is not None and template.float_ref_nodes:
        for _slot_idx, tensor_node_id in template.float_ref_nodes:
            tid = uuid.uuid4().hex
            store_tensor(tid, input_floats)
            tensor_ids.append(tid)
            flat[tensor_node_id]["inputs"]["tensor_id"] = tid

    # Patch InputNode non-IMAGE connections
    if template.value_ref_connections:
        slot_to_name = {v: k for k, v in template.input_name_to_slot.items()}
        for slot_idx, target_id, input_name in template.value_ref_connections:
            inp_name = slot_to_name.get(slot_idx)
            if inp_name and inp_name in widget_values:
                flat[target_id]["inputs"][input_name] = widget_values[inp_name]

    # Patch ScopeTensorImage nodes that serve as runtime image inputs
    if input_images and template.runtime_image_node_ids:
        img_tensor = next(iter(input_images.values()))
        for prefixed_id in template.runtime_image_node_ids:
            if prefixed_id not in flat:
                continue
            tid = uuid.uuid4().hex
            store_tensor(tid, img_tensor)
            tensor_ids.append(tid)
            flat[prefixed_id]["inputs"]["tensor_id"] = tid

    return flat, template.output_node_id, tensor_ids


def flatten_subgraph(
    parsed: ParsedWorkflow,
    widget_values: dict[str, Any],
    input_images: dict[str, torch.Tensor] | None = None,
    input_audio: dict | None = None,
    input_floats: list[float] | None = None,
) -> tuple[dict[str, dict], str, list[str]]:
    """Flatten a subgraph into a ComfyUI flat prompt dict.

    Convenience wrapper that builds a template and immediately renders it.
    For repeated calls with the same workflow, prefer build_prompt_template()
    + render_prompt() to avoid redundant work per frame.

    Args:
        parsed: The parsed workflow.
        widget_values: Runtime values for promoted widgets, keyed by widget name.
        input_images: Optional mapping of input name -> image tensor (H, W, C).
        input_audio: Optional audio dict for AUDIO type inputs.
        input_floats: Optional float values list for FLOAT type inputs.

    Returns:
        Tuple of (flat_prompt_dict, output_node_id, tensor_ids).
    """
    template = build_prompt_template(parsed)
    return render_prompt(
        template, parsed, widget_values, input_images, input_audio, input_floats
    )
