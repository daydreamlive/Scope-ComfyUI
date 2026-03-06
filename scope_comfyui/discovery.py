"""Discover and register ComfyUI workflows as Scope pipelines.

Scans the workflows/ directory for .json files, parses each as a ComfyUI
workflow with subgraph definitions, generates config classes and pipeline
classes, and registers them with Scope's pipeline registry.

At discovery time, starts a Playwright server that the ComfyUI frontend
uses for authoritative workflow-to-prompt conversion.
"""

import atexit
import logging
from pathlib import Path
from typing import Callable

from .config import build_comfyui_configuration, load_config
from .pipeline_factory import create_pipeline_class
from .schema_gen import generate_config_class
from .workflow_parser import parse_workflow

logger = logging.getLogger(__name__)

WORKFLOWS_DIR = Path(__file__).parent / "workflows"


def _start_playwright_server() -> None:
    """Build object_info and start the Playwright server singleton.

    Assumes nodes are already loaded via _ensure_nodes_loaded() so
    build_object_info() can pull from the cached get_nodes() result.
    """
    from .playwright_server import build_object_info, shutdown_server, start_server

    object_info = build_object_info()
    logger.info(
        "Built object_info with %d node types for Playwright", len(object_info)
    )

    start_server(object_info)
    atexit.register(shutdown_server)


def discover_and_register_workflows(register: Callable) -> None:
    """Scan workflows/ and register each valid workflow as a Scope pipeline.

    Starts the Playwright server (used by ``build_prompt_template()``
    for workflow flattening) before registering any workflows.

    Args:
        register: Callback from Scope's plugin system to register a pipeline class.
    """
    if not WORKFLOWS_DIR.is_dir():
        logger.info(
            "No workflows directory found at %s, skipping ComfyUI discovery",
            WORKFLOWS_DIR,
        )
        return

    workflow_files = sorted(WORKFLOWS_DIR.glob("*.json"))
    if not workflow_files:
        logger.info("No workflow JSON files found in %s", WORKFLOWS_DIR)
        return

    # Load plugin config once, shared across all workflows
    plugin_config = load_config()
    comfyui_config = build_comfyui_configuration(plugin_config)

    # Start the Playwright server (needed for build_prompt_template).
    # Nodes are already loaded by _ensure_nodes_loaded() in plugin.py.
    _start_playwright_server()

    registered = 0
    for workflow_path in workflow_files:
        try:
            parsed = parse_workflow(workflow_path)
            config_class = generate_config_class(parsed)
            pipeline_class = create_pipeline_class(
                parsed, config_class, comfyui_config=comfyui_config
            )
            register(pipeline_class)
            registered += 1
            logger.info(
                "Registered ComfyUI pipeline: %s (%s)",
                parsed.pipeline_id,
                workflow_path.name,
            )
        except Exception:
            logger.exception(
                "Failed to register workflow %s, skipping", workflow_path.name
            )

    logger.info(
        "ComfyUI plugin: registered %d/%d workflows",
        registered,
        len(workflow_files),
    )
