"""Flatten a ComfyUI subgraph into the prompt dict format for execution.

Uses Playwright + the ComfyUI frontend's ``graphToPrompt()`` to produce
the authoritative flat {node_id: {class_type, inputs}} dictionary, then
post-processes to inject Scope's bridge nodes (ScopeTensorImage,
ScopeTensorOutput, etc.) for runtime tensor passing.

The subgraph's inner nodes are prefixed to avoid ID collisions, virtual
InputNode (-10) and OutputNode (-20) are resolved into direct connections,
and promoted widget values are injected into their target inner nodes.

For efficiency in real-time pipelines, the static graph structure is built
once via build_prompt_template() and reused across frames. Only dynamic
values (widget overrides, image inputs) are patched per call via
render_prompt().
"""

import copy
import hashlib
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

    Uses the Playwright server to call the ComfyUI frontend's
    ``graphToPrompt()`` for authoritative graph traversal, widget
    resolution, and Reroute elimination. Then post-processes to inject
    Scope's bridge nodes for runtime tensor passing.

    The returned template is reused across calls via render_prompt().
    """
    from .playwright_server import get_server

    # 1. Get the authoritative flat prompt from the ComfyUI frontend
    server = get_server()
    result = server.convert_workflow(parsed.raw_workflow)
    api_prompt = result["output"]

    # 2. Map Playwright node IDs back to subgraph inner node IDs.
    #    The ComfyUI frontend prefixes inner node IDs with the outer
    #    node ID when expanding subgraphs (e.g. "60:10" for inner
    #    node 10 inside outer node 60). We strip this prefix so the
    #    IDs match the subgraph definition and render_prompt().
    outer_node_id: str | None = None
    for node in parsed.raw_workflow.get("nodes", []):
        if node.get("type") == parsed.subgraph.id:
            outer_node_id = str(node.get("id"))
            break

    pw_prefix = f"{outer_node_id}:" if outer_node_id else ""

    def _pw_to_inner(pw_id: str) -> str:
        """Strip the outer-node prefix from a Playwright node ID."""
        if pw_prefix and pw_id.startswith(pw_prefix):
            return pw_id[len(pw_prefix):]
        return pw_id

    # Build flat prompt using _prefix_id(inner_id) as keys, preserving
    # the sg0_ prefix scheme that render_prompt() expects.
    flat: dict[str, dict] = {}
    for pw_id, node_data in api_prompt.items():
        inner_id = _pw_to_inner(pw_id)
        prefixed = _prefix_id(inner_id)
        inputs: dict[str, Any] = {}
        for name, value in node_data.get("inputs", {}).items():
            if isinstance(value, list) and len(value) == 2:
                ref_inner = _pw_to_inner(str(value[0]))
                inputs[name] = [_prefix_id(ref_inner), value[1]]
            else:
                inputs[name] = value
        flat[prefixed] = {
            "class_type": node_data["class_type"],
            "inputs": inputs,
        }

    # 3. Build subgraph input/output metadata
    subgraph = parsed.subgraph
    link_map = _build_link_map(subgraph.links)

    input_name_to_slot: dict[str, int] = {}
    input_slot_types: dict[int, str] = {}
    for slot_idx, inp in enumerate(subgraph.inputs):
        input_name_to_slot[inp.get("name", "")] = slot_idx
        input_slot_types[slot_idx] = inp.get("type", "")

    # 4. Inject bridge nodes for InputNode (-10) connections
    image_ref_nodes: list[tuple[int, str]] = []
    audio_ref_nodes: list[tuple[int, str]] = []
    float_ref_nodes: list[tuple[int, str]] = []
    value_ref_connections: list[tuple[int, str, str]] = []

    # Build inner node lookup for resolving slot index -> input name
    inner_nodes_by_id: dict[str, dict] = {}
    for node in subgraph.nodes:
        inner_nodes_by_id[str(node.get("id", ""))] = node

    for link_info in link_map.values():
        if int(link_info["source_node"]) != INPUT_NODE_ID:
            continue

        source_slot = link_info["source_slot"]
        target_node_id = link_info["target_node"]
        target_slot = link_info["target_slot"]

        # Resolve the input name from the inner node's inputs array
        inner_node = inner_nodes_by_id.get(target_node_id)
        if inner_node is None:
            continue
        node_inputs_list = inner_node.get("inputs", [])
        if target_slot >= len(node_inputs_list):
            continue
        input_name = node_inputs_list[target_slot].get(
            "name", f"input_{target_slot}"
        )

        prefixed_target = _prefix_id(target_node_id)
        slot_type = input_slot_types.get(source_slot)

        if slot_type == IMAGE_TYPE:
            tensor_node_id = _prefix_id(f"tensor_img_{source_slot}")
            flat[tensor_node_id] = {
                "class_type": "ScopeTensorImage",
                "inputs": {"tensor_id": ""},
            }
            if prefixed_target in flat:
                flat[prefixed_target]["inputs"][input_name] = [
                    tensor_node_id, 0,
                ]
            image_ref_nodes.append((source_slot, tensor_node_id))
        elif slot_type == AUDIO_TYPE:
            tensor_node_id = _prefix_id(f"tensor_audio_{source_slot}")
            flat[tensor_node_id] = {
                "class_type": "ScopeTensorAudioInput",
                "inputs": {"tensor_id": ""},
            }
            if prefixed_target in flat:
                flat[prefixed_target]["inputs"][input_name] = [
                    tensor_node_id, 0,
                ]
            audio_ref_nodes.append((source_slot, tensor_node_id))
        elif slot_type == FLOAT_TYPE:
            tensor_node_id = _prefix_id(f"tensor_float_{source_slot}")
            flat[tensor_node_id] = {
                "class_type": "ScopeFloatInput",
                "inputs": {"tensor_id": ""},
            }
            if prefixed_target in flat:
                flat[prefixed_target]["inputs"][input_name] = [
                    tensor_node_id, 0,
                ]
            float_ref_nodes.append((source_slot, tensor_node_id))
        else:
            value_ref_connections.append(
                (source_slot, prefixed_target, input_name)
            )

    # 5. Inject default promoted widget values
    for widget in parsed.non_image_widgets:
        target_id = _prefix_id(widget.inner_node_id)
        if target_id in flat:
            flat[target_id]["inputs"][widget.widget_name] = widget.default_value

    # 6. Resolve output node (may add ScopeTensorOutput wrapper)
    output_node_id = _resolve_output_node(flat, link_map, parsed)

    # 7. Replace LoadImage nodes with ScopeTensorImage for runtime inputs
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


def _audio_content_id(audio: dict, node_id: str) -> str:
    """Stable tensor ID derived from audio content so ComfyUI's cache works."""
    waveform = audio["waveform"]
    sr = audio["sample_rate"]
    flat = waveform.reshape(-1)
    n = flat.numel()
    if n > 4:
        samples = (
            flat[0].item(), flat[n // 4].item(), flat[n // 2].item(),
            flat[3 * n // 4].item(), flat[-1].item(),
        )
    elif n > 0:
        samples = tuple(flat[i].item() for i in range(n))
    else:
        samples = ()
    key = f"{node_id}:{tuple(waveform.shape)}:{sr}:{samples}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _float_content_id(floats: list[float], node_id: str) -> str:
    """Stable tensor ID derived from float values so ComfyUI's cache works."""
    key = f"{node_id}:{floats}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def render_prompt(
    template: PromptTemplate,
    parsed: ParsedWorkflow,
    widget_values: dict[str, Any],
    input_images: dict[str, torch.Tensor] | None = None,
    input_audio: dict[int, dict] | None = None,
    input_floats: dict[int, list[float]] | None = None,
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
        input_audio: Optional mapping of slot_idx -> audio dict
            {"waveform": Tensor, "sample_rate": int}.
        input_floats: Optional mapping of slot_idx -> float values list.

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
    # Use content-based IDs so ComfyUI's node cache is preserved when the
    # same audio is passed across calls (avoids full re-execution).
    if input_audio and template.audio_ref_nodes:
        for slot_idx, tensor_node_id in template.audio_ref_nodes:
            slot_audio = input_audio.get(slot_idx)
            if slot_audio is None:
                continue
            tid = _audio_content_id(slot_audio, tensor_node_id)
            store_tensor(tid, slot_audio)
            tensor_ids.append(tid)
            flat[tensor_node_id]["inputs"]["tensor_id"] = tid

    # Patch InputNode FLOAT connections (synthetic ScopeFloatInput nodes)
    if input_floats and template.float_ref_nodes:
        for slot_idx, tensor_node_id in template.float_ref_nodes:
            slot_floats = input_floats.get(slot_idx)
            if slot_floats is None:
                continue
            tid = _float_content_id(slot_floats, tensor_node_id)
            store_tensor(tid, slot_floats)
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
    input_audio: dict[int, dict] | None = None,
    input_floats: dict[int, list[float]] | None = None,
) -> tuple[dict[str, dict], str, list[str]]:
    """Flatten a subgraph into a ComfyUI flat prompt dict.

    Convenience wrapper that builds a template and immediately renders it.
    For repeated calls with the same workflow, prefer build_prompt_template()
    + render_prompt() to avoid redundant work per frame.

    Args:
        parsed: The parsed workflow.
        widget_values: Runtime values for promoted widgets, keyed by widget name.
        input_images: Optional mapping of input name -> image tensor (H, W, C).
        input_audio: Optional mapping of slot_idx -> audio dict.
        input_floats: Optional mapping of slot_idx -> float values list.

    Returns:
        Tuple of (flat_prompt_dict, output_node_id, tensor_ids).
    """
    template = build_prompt_template(parsed)
    return render_prompt(
        template, parsed, widget_values, input_images, input_audio, input_floats
    )
