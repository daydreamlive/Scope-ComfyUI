"""Factory for creating Pipeline subclasses from parsed ComfyUI workflows.

Each workflow gets a unique Pipeline subclass bound to its ParsedWorkflow
and config class. The pipeline manages a dedicated asyncio event loop for
bridging Scope's sync __call__ to ComfyUI's async execution client.
"""

import asyncio
import collections
import logging
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from scope.core.pipelines.interface import Pipeline, Requirements

from .flatten import build_prompt_template, render_prompt
from .image_io import comfyui_to_scope_output, scope_frame_to_hwc
from .tensor_bridge import (
    ScopeFloatInput,
    ScopeTensorAudioInput,
    ScopeTensorAudioOutput,
    ScopeTensorImage,
    ScopeTensorOutput,
    cleanup_tensors,
)
from .workflow_parser import ParsedWorkflow

if TYPE_CHECKING:
    from scope.core.pipelines.base_schema import BasePipelineConfig

logger = logging.getLogger(__name__)


class _LoggingProgressHandler:
    """Progress handler that logs ComfyUI node execution and step progress."""

    def __init__(self):
        self.client_id = "scope-comfyui"
        self.last_node_id = None
        self.last_prompt_id = None
        self._prompt: dict[str, dict] = {}

    @property
    def receive_all_progress_notifications(self) -> bool:
        return True

    @receive_all_progress_notifications.setter
    def receive_all_progress_notifications(self, value: bool):
        pass

    @property
    def sockets_metadata(self):
        return {"__unimplemented": True}

    def set_prompt(self, prompt: dict[str, dict]) -> None:
        self._prompt = prompt

    def _node_label(self, node_id: str | None) -> str:
        if node_id is None:
            return "?"
        class_type = self._prompt.get(node_id, {}).get("class_type", node_id)
        return f"{class_type} ({node_id})"

    def send_sync(self, event, data, sid=None):
        if event == "executing" and isinstance(data, dict):
            node = data.get("node")
            if node is None:
                logger.info("ComfyUI execution complete")
            else:
                logger.info("Executing node: %s", self._node_label(node))
        elif event == "progress" and isinstance(data, dict):
            logger.info(
                "Progress: %.0f/%.0f [%s]",
                data.get("value", 0),
                data.get("max", 0),
                self._node_label(data.get("node")),
            )

    def send_progress_text(self, text, node_id, sid=None):
        pass

    def queue_updated(self, queue_remaining=None):
        pass


def _buffer_audio_wav(waveform: torch.Tensor, sample_rate: int) -> None:
    """Encode audio waveform to WAV and store in the in-memory buffer."""
    import io

    import scipy.io.wavfile

    from scope.core.audio_buffer import store_audio

    # Normalize to (S, C) numpy array
    audio = waveform.detach().cpu().float()
    if audio.ndim == 3:
        audio = audio[0]  # (B, C, S) -> (C, S)
    if audio.ndim == 2:
        audio = audio.T  # (C, S) -> (S, C)
    # Clamp to [-1, 1]
    audio = audio.clamp(-1.0, 1.0).numpy()

    buf = io.BytesIO()
    scipy.io.wavfile.write(buf, sample_rate, audio)
    wav_bytes = buf.getvalue()
    store_audio(wav_bytes)
    logger.info("Buffered audio output (%d Hz, %d bytes)", sample_rate, len(wav_bytes))


def _prepare_audio_input(audio_input_path: str | None) -> dict | None:
    """Load a WAV file and return a ComfyUI AUDIO dict.

    Args:
        audio_input_path: Path to a WAV file, or None/empty.

    Returns:
        Dict with "waveform" (Tensor) and "sample_rate" (int), or None.
    """
    if not audio_input_path:
        return None
    path = Path(audio_input_path)
    if not path.is_file():
        logger.warning("Audio input file not found: %s", path)
        return None
    try:
        import scipy.io.wavfile

        sample_rate, data = scipy.io.wavfile.read(str(path))
        audio_tensor = torch.from_numpy(data).float()
        # Normalize int16/int32 to [-1, 1]
        if data.dtype.kind == "i":
            audio_tensor = audio_tensor / (2 ** (data.dtype.itemsize * 8 - 1))
        # Shape: (S,) or (S, C) -> (1, C, S)
        if audio_tensor.ndim == 1:
            audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, S)
        else:
            audio_tensor = audio_tensor.T.unsqueeze(0)  # (S, C) -> (C, S) -> (1, C, S)
        return {"waveform": audio_tensor, "sample_rate": sample_rate}
    except Exception:
        logger.warning("Failed to load audio input: %s", path, exc_info=True)
        return None


def _prepare_float_input(float_values: list[float] | None) -> list[float] | None:
    """Passthrough wrapper for float curve values."""
    if not float_values:
        return None
    return float_values


def _run_event_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Run an event loop in a background thread."""
    asyncio.set_event_loop(loop)
    loop.run_forever()


def create_pipeline_class(
    parsed: ParsedWorkflow,
    config_class: type["BasePipelineConfig"],
    comfyui_config: dict[str, Any] | None = None,
) -> type[Pipeline]:
    """Create a Pipeline subclass for a specific ComfyUI workflow.

    Args:
        parsed: The parsed workflow definition.
        config_class: The generated Pydantic config class.
        comfyui_config: Optional ComfyUI Configuration dict passed to the
            embedded Comfy client. Controls custom node paths, model
            directories, etc.

    Returns:
        A new Pipeline subclass that executes the ComfyUI workflow.
    """
    # Capture in closure for the class methods
    _parsed = parsed
    _config_class = config_class
    _comfyui_config = comfyui_config

    class ComfyUIPipeline(Pipeline):
        """Pipeline that executes a ComfyUI workflow via the embedded client."""

        @classmethod
        def get_config_class(cls) -> type["BasePipelineConfig"]:
            return _config_class

        def __init__(self, **kwargs: Any):
            self._parsed = _parsed
            self._is_audio = _parsed.output_type == "audio"
            self._client = None
            self._client_cm = None
            self._event_loop: asyncio.AbstractEventLoop | None = None
            self._loop_thread: threading.Thread | None = None

            # Store initial config values (non-load params may be updated per call)
            self._init_kwargs = kwargs
            self._progress_handler = _LoggingProgressHandler()

            # Execution cache state
            self._cached_frames: torch.Tensor | None = None
            self._cached_audio: dict | None = None  # {"waveform": Tensor, "sample_rate": int}
            self._frame_index: int = 0
            self._last_widget_values: dict[str, Any] | None = None
            self._last_generation_trigger: int | None = None
            self._last_frame_time: float | None = None

            # continuous_on_demand prefetch state
            self._prefetch_queue: collections.deque[torch.Tensor] = collections.deque()
            self._prefetch_future: Future | None = None
            self._last_exec_widget_values: dict[str, Any] | None = None
            self._has_completed_cycle: bool = False

            self._setup_event_loop()
            self._setup_client()

            # Build ExportedNodes so all registered ComfyUI node classes
            # (including custom nodes from the configured base_path) plus
            # Scope's bridge nodes are visible in executor threads.
            from comfy.nodes.package_typing import ExportedNodes

            self._custom_nodes = ExportedNodes()

            # Copy all globally-loaded node classes into the execution context
            try:
                from comfy.nodes_context import get_nodes

                for name, cls in get_nodes().NODE_CLASS_MAPPINGS.items():
                    self._custom_nodes.NODE_CLASS_MAPPINGS[name] = cls
            except Exception:
                pass

            # Load custom nodes from the workspace custom_nodes directory.
            # This requires the vanilla environment shims (folder_paths,
            # nodes, etc. as top-level modules) to be set up first, then
            # scanning and importing each custom_nodes/ package.
            if _comfyui_config is not None:
                try:
                    from comfy_compatibility.vanilla import (
                        prepare_vanilla_environment,
                    )
                    from comfy.nodes.vanilla_node_importing import (
                        _vanilla_load_custom_nodes_2,
                    )

                    prepare_vanilla_environment()
                    cwd = getattr(_comfyui_config, "cwd", None)
                    if cwd:
                        import os

                        custom_nodes_dir = os.path.join(cwd, "custom_nodes")
                        if os.path.isdir(custom_nodes_dir):
                            loaded = _vanilla_load_custom_nodes_2(
                                [custom_nodes_dir]
                            )
                            self._custom_nodes.update(loaded)
                            logger.info(
                                "Loaded %d custom node classes from %s",
                                len(loaded.NODE_CLASS_MAPPINGS),
                                custom_nodes_dir,
                            )
                except Exception:
                    logger.warning(
                        "Failed to load workspace custom nodes",
                        exc_info=True,
                    )

            # Register Scope tensor bridge nodes (overwrite if already present)
            self._custom_nodes.NODE_CLASS_MAPPINGS["ScopeTensorImage"] = ScopeTensorImage
            self._custom_nodes.NODE_CLASS_MAPPINGS["ScopeTensorOutput"] = ScopeTensorOutput
            self._custom_nodes.NODE_CLASS_MAPPINGS["ScopeTensorAudioOutput"] = ScopeTensorAudioOutput
            self._custom_nodes.NODE_CLASS_MAPPINGS["ScopeTensorAudioInput"] = ScopeTensorAudioInput
            self._custom_nodes.NODE_CLASS_MAPPINGS["ScopeFloatInput"] = ScopeFloatInput

            # Pre-build the static prompt template (after client setup
            # ensures ComfyUI node classes are available for INPUT_TYPES).
            self._prompt_template = build_prompt_template(self._parsed)

            self._warmup()

        def _warmup(self) -> None:
            """Run a single warmup execution to pre-load models into VRAM."""
            if self._is_audio:
                logger.info(
                    "Skipping warmup for audio pipeline %s "
                    "(requires audio input; models will load on first call)",
                    self._parsed.pipeline_id,
                )
                return

            logger.info("Running warmup for %s", self._parsed.pipeline_id)
            start = time.monotonic()
            try:
                widget_values = self._collect_widget_values({})
                input_images = None
                if self._parsed.subgraph.has_image_input:
                    dummy = torch.zeros(1, 512, 512, 3, dtype=torch.uint8)
                    input_images = self._prepare_image_inputs([dummy])
                self._execute_and_extract(widget_values, input_images)
                elapsed = time.monotonic() - start
                logger.info(
                    "Warmup complete for %s (%.1fs)",
                    self._parsed.pipeline_id,
                    elapsed,
                )
            except Exception:
                logger.warning(
                    "Warmup failed for %s, models will load on first call",
                    self._parsed.pipeline_id,
                    exc_info=True,
                )

        def _setup_event_loop(self) -> None:
            """Create a dedicated event loop in a background thread."""
            self._event_loop = asyncio.new_event_loop()
            self._loop_thread = threading.Thread(
                target=_run_event_loop,
                args=(self._event_loop,),
                daemon=True,
                name=f"comfyui-loop-{self._parsed.pipeline_id}",
            )
            self._loop_thread.start()

        def _setup_client(self) -> None:
            """Initialize and enter the ComfyUI client on the event loop.

            The client context is kept alive for the pipeline's lifetime so
            that models remain loaded in VRAM between __call__ invocations.

            We pass configuration=None to the client so that its internal
            _execute_prompt does not call init_default_paths (with
            replace_existing=True) on every queue_prompt call, which would
            wipe any extra model paths we added. Instead, we populate the
            execution context's folder_names_and_paths ourselves after
            __aenter__. Since the client stores configuration=None,
            _execute_prompt only calls init_default_paths when
            folder_names_and_paths is empty (first call), which it won't
            be because we pre-populate it here.
            """
            async def _init_client():
                from comfy.client.embedded_comfy_client import EmbeddedComfyClient

                self._client_cm = EmbeddedComfyClient(
                    configuration=None,
                    progress_handler=self._progress_handler,
                )
                self._client = await self._client_cm.__aenter__()

                if _comfyui_config is not None:
                    from comfy.cmd.folder_paths import init_default_paths
                    from comfy.execution_context import current_execution_context
                    from comfy.extra_config import load_extra_path_config

                    ctx = current_execution_context()
                    folder_names = ctx.folder_names_and_paths

                    # Replace the default paths with our configured paths
                    # (cwd, base_paths, etc.). The FolderNames object is
                    # shared by reference with executor threads via
                    # ContextVarExecutor's shallow context copy.
                    init_default_paths(
                        folder_names,
                        _comfyui_config,
                        replace_existing=True,
                    )

                    # Load extra model path configs that the embedded
                    # client's _execute_prompt never handles.
                    extra_configs = getattr(
                        _comfyui_config, "extra_model_paths_config", None
                    )
                    if extra_configs:
                        for config_path in extra_configs:
                            load_extra_path_config(config_path, folder_names)

            future = asyncio.run_coroutine_threadsafe(
                _init_client(), self._event_loop
            )
            future.result(timeout=60)

        def prepare(self, **kwargs: Any) -> Requirements:
            if self._parsed.subgraph.has_image_input:
                return Requirements(input_size=1)
            return Requirements(input_size=0)

        def _collect_widget_values(self, kwargs: dict[str, Any]) -> dict[str, Any]:
            """Collect runtime widget values from kwargs and init defaults."""
            widget_values: dict[str, Any] = {}
            for widget in self._parsed.non_image_widgets:
                if widget.name in kwargs:
                    widget_values[widget.name] = kwargs[widget.name]
                elif widget.name in self._init_kwargs:
                    widget_values[widget.name] = self._init_kwargs[widget.name]
                elif widget.default_value is not None:
                    widget_values[widget.name] = widget.default_value
            return widget_values

        def _prepare_image_inputs(
            self, video: list | None,
        ) -> dict[str, torch.Tensor] | None:
            """Prepare image inputs from video frames if applicable."""
            if video and self._parsed.subgraph.has_image_input:
                frame = video[0]  # (1, H, W, C) uint8
                return {"image": scope_frame_to_hwc(frame)}
            return None

        def _execute_and_extract(
            self,
            widget_values: dict[str, Any],
            input_images: dict[str, torch.Tensor] | None,
            input_audio: dict | None = None,
            input_floats: list[float] | None = None,
        ) -> torch.Tensor | dict:
            """Render prompt, execute, extract output, and clean up tensors.

            Returns:
                For video: output tensor of shape (N, H, W, C) float32.
                For audio: dict with "waveform" tensor and "sample_rate" int.
            """
            prompt, output_node_id, tensor_ids = render_prompt(
                self._prompt_template, self._parsed, widget_values, input_images,
                input_audio, input_floats,
            )
            try:
                outputs = self._execute_prompt(prompt, output_node_id)
                if self._is_audio:
                    return self._extract_audio_output(outputs, output_node_id)
                return self._extract_output(outputs, output_node_id)
            finally:
                cleanup_tensors(tensor_ids)

        def _serve_cached_frame(self, playback_fps: float) -> dict:
            """Serve the next frame from cache, throttled by playback_fps.

            Returns a single-frame dict. Advances frame_index only if enough
            time has elapsed according to playback_fps.
            """
            n = self._cached_frames.shape[0]
            now = time.monotonic()
            if self._last_frame_time is not None:
                elapsed = now - self._last_frame_time
                if elapsed >= 1.0 / playback_fps:
                    self._frame_index += 1
                    self._last_frame_time = now
            else:
                # First frame serve after a fresh cache
                self._last_frame_time = now

            frame = self._cached_frames[self._frame_index % n]
            return {"video": frame.unsqueeze(0)}

        def _has_params_changed(
            self, widget_values: dict[str, Any], generation_trigger: int
        ) -> bool:
            """Check if widget values or generation trigger have changed."""
            if self._last_widget_values is None:
                return True
            params_changed = widget_values != self._last_widget_values
            trigger_changed = generation_trigger != self._last_generation_trigger
            return params_changed or trigger_changed

        def _start_prefetch(
            self,
            widget_values: dict[str, Any],
            input_images: dict[str, torch.Tensor] | None,
            prefetch_queue_depth: int,
        ) -> None:
            """Kick off a background prefetch if capacity allows."""
            in_flight = len(self._prefetch_queue) + (
                1 if self._prefetch_future is not None else 0
            )
            if in_flight >= prefetch_queue_depth:
                return

            # Capture widget values for staleness detection
            self._last_exec_widget_values = widget_values.copy()

            # Render the prompt now (on the calling thread) so the async
            # coroutine only does execution, not prompt building.
            prompt, output_node_id, tensor_ids = render_prompt(
                self._prompt_template, self._parsed, widget_values, input_images
            )

            custom_nodes = self._custom_nodes
            self._progress_handler.set_prompt(prompt)

            async def _prefetch_run():
                from comfy.execution_context import context_add_custom_nodes

                try:
                    with context_add_custom_nodes(custom_nodes):
                        outputs = await self._client.queue_prompt(prompt)
                    result = self._extract_output(outputs, output_node_id)
                    return result
                finally:
                    cleanup_tensors(tensor_ids)

            self._prefetch_future = asyncio.run_coroutine_threadsafe(
                _prefetch_run(), self._event_loop
            )

        def _collect_prefetch(self) -> None:
            """If the in-flight prefetch is done, collect it into the queue."""
            if self._prefetch_future is not None and self._prefetch_future.done():
                try:
                    result = self._prefetch_future.result()
                    # Only enqueue if params haven't gone stale
                    if self._last_exec_widget_values == self._last_widget_values:
                        self._prefetch_queue.append(result)
                except Exception:
                    logger.warning(
                        "Prefetch execution failed", exc_info=True
                    )
                self._prefetch_future = None

        def _cancel_prefetch(self) -> None:
            """Cancel in-flight prefetch and clear the queue."""
            if self._prefetch_future is not None:
                self._prefetch_future.cancel()
                self._prefetch_future = None
            self._prefetch_queue.clear()
            self._last_exec_widget_values = None

        def _execute_fresh(
            self,
            widget_values: dict[str, Any],
            input_images: dict[str, torch.Tensor] | None,
            generation_trigger: int,
        ) -> None:
            """Execute the workflow and reset all cache state."""
            result = self._execute_and_extract(widget_values, input_images)
            self._cached_frames = result
            self._last_widget_values = widget_values.copy()
            self._last_generation_trigger = generation_trigger
            self._frame_index = 0
            self._last_frame_time = None
            self._has_completed_cycle = False

        def _collect_audio_inputs(self, kwargs: dict[str, Any]) -> dict[int, dict] | None:
            """Collect per-slot audio inputs from kwargs."""
            audio_map: dict[int, dict] = {}
            for audio_inp in self._parsed.subgraph.audio_inputs:
                field_name = f"audio_input_{audio_inp.slot_idx}"
                audio_path = kwargs.get(field_name)
                audio = _prepare_audio_input(audio_path)
                if audio is not None:
                    audio_map[audio_inp.slot_idx] = audio
            return audio_map or None

        def _collect_float_inputs(self, kwargs: dict[str, Any]) -> dict[int, list[float]] | None:
            """Collect per-slot float inputs from kwargs."""
            float_map: dict[int, list[float]] = {}
            for float_inp in self._parsed.subgraph.float_inputs:
                field_name = f"float_values_{float_inp.slot_idx}"
                floats = _prepare_float_input(kwargs.get(field_name))
                if floats is not None:
                    float_map[float_inp.slot_idx] = floats
            return float_map or None

        def _call_audio(self, **kwargs: Any) -> dict:
            """Execute an audio pipeline workflow.

            Audio pipelines use on_demand caching: generate once, cache the
            result, and re-execute only when params change. Each call returns
            a static dummy video frame (waveform visualization placeholder)
            while the actual audio is written to disk for the middleware.

            Returns:
                Dict with "video" containing a single black frame.
            """
            generation_trigger = kwargs.get("generation_trigger", 0)
            widget_values = self._collect_widget_values(kwargs)

            trigger_changed = generation_trigger != self._last_generation_trigger
            if self._cached_audio is not None and not trigger_changed:
                # Return cached dummy frame
                return {"video": self._cached_frames}

            # Prepare per-slot audio and float inputs
            input_audio = self._collect_audio_inputs(kwargs)
            input_floats = self._collect_float_inputs(kwargs)

            # Execute and get audio output
            audio_result = self._execute_and_extract(
                widget_values, None, input_audio, input_floats
            )

            # Buffer WAV in memory for the HTTP endpoint
            waveform = audio_result["waveform"]
            sample_rate = audio_result["sample_rate"]
            _buffer_audio_wav(waveform, sample_rate)

            # Cache the audio result and a dummy video frame
            self._cached_audio = audio_result
            self._cached_frames = torch.zeros(1, 64, 64, 3, dtype=torch.float32)
            self._last_widget_values = widget_values.copy()
            self._last_generation_trigger = generation_trigger

            return {"video": self._cached_frames}

        def __call__(self, **kwargs: Any) -> dict:
            """Execute the ComfyUI workflow.

            For audio pipelines, delegates to _call_audio().

            For video pipelines, behavior depends on execution_mode:
            - continuous: execute every call, return full result
            - on_demand: execute only on param/trigger change, cache and loop
            - continuous_on_demand: like on_demand with background pre-fetching

            Args:
                video: List of input frame tensors (if video mode).
                **kwargs: Promoted widget values from the UI.

            Returns:
                Dict with "video" containing output frames in [0, 1] range.
            """
            if self._is_audio:
                return self._call_audio(**kwargs)

            video = kwargs.get("video")
            execution_mode = kwargs.get("execution_mode", "continuous")
            generation_trigger = kwargs.get("generation_trigger", 0)
            playback_fps = kwargs.get("playback_fps", 30.0)
            prefetch_queue_depth = kwargs.get("prefetch_queue_depth", 1)

            widget_values = self._collect_widget_values(kwargs)
            input_images = self._prepare_image_inputs(video)

            # --- continuous mode: execute every call, no caching ---
            if execution_mode == "continuous":
                result = self._execute_and_extract(widget_values, input_images)
                return {"video": result}

            # --- on_demand mode ---
            if execution_mode == "on_demand":
                trigger_changed = generation_trigger != self._last_generation_trigger
                if self._cached_frames is not None and not trigger_changed:
                    return self._serve_cached_frame(playback_fps)

                self._execute_fresh(widget_values, input_images, generation_trigger)
                return self._serve_cached_frame(playback_fps)

            # --- continuous_on_demand mode ---
            params_changed = self._has_params_changed(
                widget_values, generation_trigger
            )

            # Collect any completed prefetch
            self._collect_prefetch()

            if params_changed:
                # Discard stale prefetch work
                self._cancel_prefetch()

                # Execute synchronously with new params
                self._execute_fresh(widget_values, input_images, generation_trigger)

                # Kick off background prefetch for the next batch
                self._start_prefetch(
                    widget_values, input_images, prefetch_queue_depth
                )
                return self._serve_cached_frame(playback_fps)

            if self._cached_frames is None:
                # First call, no cache yet
                self._execute_fresh(widget_values, input_images, generation_trigger)

                self._start_prefetch(
                    widget_values, input_images, prefetch_queue_depth
                )
                return self._serve_cached_frame(playback_fps)

            # Serve cached frames, tracking cycle completion
            n = self._cached_frames.shape[0]
            old_index = self._frame_index

            response = self._serve_cached_frame(playback_fps)

            # Detect if we completed a full cycle (frame_index wrapped)
            if self._frame_index != old_index and self._frame_index % n == 0:
                self._has_completed_cycle = True

            # Swap in prefetched batch after a full cycle completes
            if self._has_completed_cycle and self._prefetch_queue:
                self._cached_frames = self._prefetch_queue.popleft()
                self._frame_index = 0
                self._last_frame_time = None
                self._has_completed_cycle = False
                response = self._serve_cached_frame(playback_fps)

            # Keep prefetch pipeline fed
            self._start_prefetch(
                widget_values, input_images, prefetch_queue_depth
            )

            return response

        def _execute_prompt(
            self, prompt: dict[str, dict], output_node_id: str
        ) -> dict:
            """Execute a ComfyUI prompt and return the outputs dict."""
            from comfy.execution_context import context_add_custom_nodes

            self._progress_handler.set_prompt(prompt)
            custom_nodes = self._custom_nodes

            async def _run():
                with context_add_custom_nodes(custom_nodes):
                    return await self._client.queue_prompt(prompt)

            future = asyncio.run_coroutine_threadsafe(
                _run(), self._event_loop
            )
            return future.result(timeout=300)  # 5 min timeout

        def _extract_output(
            self, outputs: dict, output_node_id: str
        ) -> torch.Tensor:
            """Extract output image tensor from ComfyUI execution results."""
            node_output = outputs.get(output_node_id, {})

            # Check for direct image tensor output
            if "images" in node_output:
                images = node_output["images"]
                if isinstance(images, torch.Tensor):
                    return comfyui_to_scope_output(images)
                if isinstance(images, list) and images and isinstance(images[0], torch.Tensor):
                    return comfyui_to_scope_output(images[0])

            # Fallback: check all outputs for image tensors
            for key, value in node_output.items():
                if isinstance(value, torch.Tensor) and value.ndim == 4:
                    return comfyui_to_scope_output(value)

            logger.warning(
                "No image output found for node %s, returning black frame",
                output_node_id,
            )
            return torch.zeros(1, 512, 512, 3, dtype=torch.float32)

        def _extract_audio_output(
            self, outputs: dict, output_node_id: str
        ) -> dict:
            """Extract audio output from ComfyUI execution results.

            Returns:
                Dict with "waveform" (Tensor) and "sample_rate" (int).
            """
            node_output = outputs.get(output_node_id, {})

            # ScopeTensorAudioOutput returns {"audio": [audio_dict]}
            if "audio" in node_output:
                audio = node_output["audio"]
                if isinstance(audio, list) and audio:
                    audio = audio[0]
                if isinstance(audio, dict) and "waveform" in audio:
                    return {
                        "waveform": audio["waveform"],
                        "sample_rate": audio["sample_rate"],
                    }

            # Fallback: search all outputs for audio-shaped dicts
            for key, value in node_output.items():
                if isinstance(value, dict) and "waveform" in value:
                    return {
                        "waveform": value["waveform"],
                        "sample_rate": value["sample_rate"],
                    }
                if isinstance(value, list) and value:
                    item = value[0]
                    if isinstance(item, dict) and "waveform" in item:
                        return {
                            "waveform": item["waveform"],
                            "sample_rate": item["sample_rate"],
                        }

            logger.warning(
                "No audio output found for node %s",
                output_node_id,
            )
            # Return silence
            return {
                "waveform": torch.zeros(1, 1, 44100, dtype=torch.float32),
                "sample_rate": 44100,
            }

        def __del__(self) -> None:
            """Clean up prefetch state, client context, and event loop."""
            if hasattr(self, "_prefetch_future") and self._prefetch_future is not None:
                self._prefetch_future.cancel()
                self._prefetch_future = None
            if hasattr(self, "_prefetch_queue"):
                self._prefetch_queue.clear()
            if self._event_loop is not None and self._event_loop.is_running():
                if hasattr(self, "_client_cm") and self._client_cm is not None:
                    try:
                        future = asyncio.run_coroutine_threadsafe(
                            self._client_cm.__aexit__(None, None, None),
                            self._event_loop,
                        )
                        future.result(timeout=10)
                    except Exception:
                        pass
                self._event_loop.call_soon_threadsafe(self._event_loop.stop)
            if self._loop_thread is not None:
                self._loop_thread.join(timeout=5)

    # Give the class a unique name for debugging
    ComfyUIPipeline.__name__ = f"ComfyUI_{_parsed.workflow_name.replace(' ', '_')}"
    ComfyUIPipeline.__qualname__ = ComfyUIPipeline.__name__

    return ComfyUIPipeline
