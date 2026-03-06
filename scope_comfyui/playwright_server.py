"""Playwright-based ComfyUI workflow flattener.

Runs a headless Chromium browser against a lightweight stub HTTP server
that serves the ComfyUI frontend static files plus a /api/object_info
endpoint built from the loaded node classes. Workflow JSON is loaded via
``app.loadGraphData()`` and converted to API-format prompt via
``app.graphToPrompt()``, producing the authoritative flat prompt dict
that ``EmbeddedComfyClient.queue_prompt()`` accepts.

The server + browser are started once (at plugin discovery time) and
reused across all workflow conversions, then shut down via atexit.
"""

import asyncio
import logging
import mimetypes
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

from aiohttp import web

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Locate ComfyUI frontend static files
# ---------------------------------------------------------------------------

def _find_frontend_dir() -> Path:
    """Find the ComfyUI frontend static directory from the installed package."""
    import comfyui_frontend_package

    frontend_dir = Path(comfyui_frontend_package.__path__[0]) / "static"
    if not frontend_dir.is_dir():
        raise FileNotFoundError(
            f"ComfyUI frontend static directory not found at {frontend_dir}"
        )
    return frontend_dir


# ---------------------------------------------------------------------------
# Build /api/object_info from loaded node classes
# ---------------------------------------------------------------------------

def build_object_info(
    extra_mappings: dict | None = None,
    extra_display_names: dict | None = None,
) -> dict:
    """Build the /api/object_info response dict from loaded ComfyUI nodes.

    Merges the global NODE_CLASS_MAPPINGS with any extra mappings (e.g.
    from custom workspace nodes).
    """
    from comfy.nodes_context import get_nodes

    nodes = get_nodes()
    mappings = dict(nodes.NODE_CLASS_MAPPINGS)
    display_names = dict(getattr(nodes, "NODE_DISPLAY_NAME_MAPPINGS", {}))

    if extra_mappings:
        mappings.update(extra_mappings)
    if extra_display_names:
        display_names.update(extra_display_names)

    out: dict[str, dict] = {}
    for name, cls in mappings.items():
        try:
            info: dict[str, Any] = {}
            info["input"] = cls.INPUT_TYPES()
            info["input_order"] = {
                key: list(value.keys())
                for key, value in cls.INPUT_TYPES().items()
            }
            info["is_input_list"] = getattr(cls, "INPUT_IS_LIST", False)
            raw_return = getattr(cls, "RETURN_TYPES", ())
            return_types = [
                "*" if isinstance(rt, list) and rt == [] else rt
                for rt in raw_return
            ]
            info["output"] = return_types
            info["output_is_list"] = (
                cls.OUTPUT_IS_LIST
                if hasattr(cls, "OUTPUT_IS_LIST")
                else [False] * len(return_types)
            )
            info["output_name"] = (
                cls.RETURN_NAMES
                if hasattr(cls, "RETURN_NAMES")
                else info["output"]
            )
            info["name"] = name
            info["display_name"] = display_names.get(name, name)
            info["description"] = getattr(cls, "DESCRIPTION", "")
            info["python_module"] = getattr(
                cls, "RELATIVE_PYTHON_MODULE", "nodes"
            )
            info["category"] = getattr(cls, "CATEGORY", "sd")
            info["output_node"] = bool(getattr(cls, "OUTPUT_NODE", False))
            if hasattr(cls, "OUTPUT_TOOLTIPS"):
                info["output_tooltips"] = cls.OUTPUT_TOOLTIPS
            if getattr(cls, "DEPRECATED", False):
                info["deprecated"] = True
            if getattr(cls, "EXPERIMENTAL", False):
                info["experimental"] = True
            out[name] = info
        except Exception:
            logger.warning(
                "Failed to get info for node %s: %s",
                name,
                traceback.format_exc(),
            )
    return out


# ---------------------------------------------------------------------------
# Stub HTTP server (serves ComfyUI frontend + minimal API endpoints)
# ---------------------------------------------------------------------------

def _create_stub_app(object_info: dict, frontend_dir: Path) -> web.Application:
    """Create an aiohttp app that stubs the ComfyUI backend API.

    Serves the real ComfyUI frontend static files and provides minimal
    API responses so the frontend initializes without errors.
    """
    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
    mimetypes.add_type("application/json", ".json")

    app = web.Application()

    async def handle_object_info(request: web.Request) -> web.Response:
        return web.json_response(object_info)

    async def handle_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({
            "type": "status",
            "data": {"status": {"exec_info": {"queue_remaining": 0}}},
        })
        async for _msg in ws:
            pass
        return ws

    async def handle_json(request: web.Request) -> web.Response:
        return web.json_response({})

    async def handle_list(request: web.Request) -> web.Response:
        return web.json_response([])

    async def handle_prompt(request: web.Request) -> web.Response:
        return web.json_response({"exec_info": {"queue_remaining": 0}})

    async def handle_system_stats(request: web.Request) -> web.Response:
        return web.json_response({
            "system": {
                "os": "posix",
                "ram_total": 0,
                "ram_free": 0,
                "comfyui_version": "0.0.0",
                "python_version": sys.version,
                "pytorch_version": "0.0.0",
                "embedded_python": False,
                "argv": [],
            },
            "devices": [],
        })

    async def handle_userdata(request: web.Request) -> web.Response:
        return web.json_response({}, status=404)

    async def handle_css(request: web.Request) -> web.Response:
        return web.Response(text="", content_type="text/css")

    async def handle_static(request: web.Request) -> web.Response:
        path = request.path.lstrip("/") or "index.html"
        file_path = frontend_dir / path
        if file_path.is_file():
            content_type, _ = mimetypes.guess_type(str(file_path))
            return web.FileResponse(
                file_path,
                headers={"Content-Type": content_type or "application/octet-stream"},
            )
        return web.Response(status=404, text=f"Not found: {path}")

    # API routes
    app.router.add_get("/ws", handle_ws)
    app.router.add_get("/api/object_info", handle_object_info)
    app.router.add_get("/api/extensions", handle_list)
    app.router.add_get("/api/extensions/", handle_list)
    app.router.add_get("/api/embeddings", handle_list)
    app.router.add_get("/api/prompt", handle_prompt)
    app.router.add_get("/api/settings", handle_json)
    app.router.add_get("/api/settings/{name}", handle_json)
    app.router.add_get("/api/users", handle_json)
    app.router.add_post("/api/users", handle_json)
    app.router.add_get("/api/userdata/{path:.*}", handle_userdata)
    app.router.add_post("/api/userdata/{path:.*}", handle_userdata)
    app.router.add_get("/api/workflow_templates", handle_list)
    app.router.add_get("/api/global_subgraphs", handle_list)
    app.router.add_get("/api/global_subgraphs/", handle_list)
    app.router.add_get("/api/system_stats", handle_system_stats)
    app.router.add_get("/user.css", handle_css)
    app.router.add_get("/api/userdata/user.css", handle_css)
    app.router.add_get("/api/logs", handle_json)
    app.router.add_get("/api/logs/raw", handle_json)
    app.router.add_get("/api/remote/config", handle_json)
    app.router.add_get("/api/free", handle_json)
    app.router.add_post("/api/free", handle_json)
    app.router.add_get("/api/experiment/models", handle_list)
    # Catch-all for frontend static files
    app.router.add_route("GET", "/{path:.*}", handle_static)

    return app


# ---------------------------------------------------------------------------
# PlaywrightServer: manages browser + stub server lifecycle
# ---------------------------------------------------------------------------

class PlaywrightServer:
    """Singleton manager for a headless Chromium browser + stub server.

    The browser and server are started once and reused for all workflow
    conversions. A threading lock serializes ``convert_workflow`` calls
    since a single Playwright page cannot handle concurrent navigations.
    """

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._runner: web.AppRunner | None = None
        self._pw: Any = None  # playwright context manager
        self._browser: Any = None
        self._page: Any = None
        self._url: str | None = None
        self._started = False
        self._start_lock = threading.Lock()
        self._convert_lock = threading.Lock()

    # -- public API (synchronous, called from any thread) ------------------

    def start(self, object_info: dict) -> None:
        """Start the stub server and browser. Idempotent."""
        with self._start_lock:
            if self._started:
                return
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._run_loop, daemon=True, name="playwright-server",
            )
            self._thread.start()

            future = asyncio.run_coroutine_threadsafe(
                self._async_start(object_info), self._loop,
            )
            future.result(timeout=60)
            self._started = True
            logger.info("Playwright server started at %s", self._url)

    def convert_workflow(self, workflow_json: dict) -> dict:
        """Convert a LiteGraph workflow JSON to API-format prompt.

        Thread-safe: serializes concurrent calls via a lock.

        Returns:
            Dict with ``output`` (the flat prompt) and ``workflow`` keys.

        Raises:
            RuntimeError: If the server is not started or conversion fails.
        """
        if not self._started:
            raise RuntimeError("PlaywrightServer not started")
        with self._convert_lock:
            future = asyncio.run_coroutine_threadsafe(
                self._async_convert(workflow_json), self._loop,
            )
            return future.result(timeout=30)

    def shutdown(self) -> None:
        """Shut down the browser and server. Safe to call multiple times."""
        with self._start_lock:
            if not self._started:
                return
            self._started = False

        try:
            future = asyncio.run_coroutine_threadsafe(
                self._async_shutdown(), self._loop,
            )
            future.result(timeout=10)
        except Exception:
            logger.warning("Error during Playwright server shutdown", exc_info=True)

        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5)
        logger.info("Playwright server shut down")

    # -- internal async implementation -------------------------------------

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    async def _async_start(self, object_info: dict) -> None:
        from playwright.async_api import async_playwright

        frontend_dir = _find_frontend_dir()

        # Start stub HTTP server on a random port
        app = _create_stub_app(object_info, frontend_dir)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self._url = f"http://127.0.0.1:{port}"

        # Launch headless Chromium
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=True)
        self._page = await self._browser.new_page()

        # Navigate and wait for ComfyUI app to initialize
        await self._page.goto(self._url, wait_until="domcontentloaded")
        await self._page.wait_for_function(
            "() => window.app && window.app.graph",
            timeout=30000,
        )

    async def _async_convert(self, workflow_json: dict) -> dict:
        result = await self._page.evaluate(
            """async (workflowJson) => {
                try {
                    await app.loadGraphData(workflowJson, true, true);
                    await new Promise(r => setTimeout(r, 200));
                    const result = await app.graphToPrompt();
                    return { success: true, output: result.output, workflow: result.workflow };
                } catch (e) {
                    return { success: false, error: e.message, stack: e.stack };
                }
            }""",
            workflow_json,
        )
        if not result["success"]:
            raise RuntimeError(
                f"graphToPrompt failed: {result['error']}\n"
                f"{result.get('stack', '')}"
            )
        return result

    async def _async_shutdown(self) -> None:
        if self._browser is not None:
            await self._browser.close()
        if self._pw is not None:
            await self._pw.stop()
        if self._runner is not None:
            await self._runner.cleanup()


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_server: PlaywrightServer | None = None


def start_server(object_info: dict) -> None:
    """Start the singleton Playwright server. Idempotent."""
    global _server
    if _server is None:
        _server = PlaywrightServer()
    _server.start(object_info)


def get_server() -> PlaywrightServer:
    """Return the running Playwright server singleton.

    Raises:
        RuntimeError: If the server has not been started.
    """
    if _server is None or not _server._started:
        raise RuntimeError(
            "Playwright server not started. "
            "Call start_server() during plugin discovery."
        )
    return _server


def shutdown_server() -> None:
    """Shut down the singleton Playwright server (if running)."""
    global _server
    if _server is not None:
        _server.shutdown()
        _server = None
