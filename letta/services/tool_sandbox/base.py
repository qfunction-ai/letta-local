import importlib
import inspect
import os
import pickle
import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from letta.constants import LETTA_FILE_PERSISTENCE_TOOL_MODULE_NAME, LETTA_MULTI_AGENT_TOOL_MODULE_NAME
from letta.functions.helpers import generate_model_from_args_json_schema
from letta.log import get_logger
from letta.otel.tracing import trace_method
from letta.schemas.agent import AgentState
from letta.schemas.enums import ToolSourceType, ToolType
from letta.schemas.sandbox_config import SandboxConfig
from letta.schemas.tool import Tool
from letta.schemas.tool_execution_result import ToolExecutionResult
from letta.services.helpers.tool_execution_helper import add_imports_and_pydantic_schemas_for_args
from letta.services.helpers.tool_parser_helper import convert_param_to_str_value, parse_function_arguments
from letta.services.sandbox_config_manager import SandboxConfigManager
from letta.services.tool_manager import ToolManager
from letta.types import JsonDict, JsonValue

logger = get_logger(__name__)


class AsyncToolSandboxBase(ABC):
    NAMESPACE = uuid.NAMESPACE_DNS
    LOCAL_SANDBOX_RESULT_START_MARKER = uuid.uuid5(NAMESPACE, "local-sandbox-result-start-marker").bytes
    LOCAL_SANDBOX_RESULT_VAR_NAME = "result_ZQqiequkcFwRwwGQMqkt"

    def __init__(
        self,
        tool_name: str,
        args: JsonDict,
        user,
        tool_id: str,
        agent_id: Optional[str] = None,
        project_id: Optional[str] = None,
        tool_object: Optional[Tool] = None,
        sandbox_config: Optional[SandboxConfig] = None,
        sandbox_env_vars: Optional[Dict[str, Any]] = None,
    ):
        self.tool_name = tool_name
        self.args = args
        self.user = user
        self.agent_id = agent_id
        self.project_id = project_id
        self.tool_id = tool_id
        self.tool = tool_object

        # Store provided values or create manager to fetch them later
        self.provided_sandbox_config = sandbox_config
        self.provided_sandbox_env_vars = sandbox_env_vars

        # Only create the manager if we need to (lazy initialization)
        self._sandbox_config_manager = None

        self._initialized = False

    async def _init_async(self):
        """Must be called inside the run method before the sandbox can be used"""
        if not self._initialized:
            if not self.tool:
                self.tool = await ToolManager().get_tool_by_name_async(tool_name=self.tool_name, actor=self.user)

            # missing tool
            if self.tool is None:
                raise ValueError(
                    f"Agent attempted to invoke tool {self.tool_name} that does not exist for organization {self.user.organization_id}"
                )

            if not self.tool.source_code and self.tool.tool_type == ToolType.LETTA_MULTI_AGENT_CORE:
                module = importlib.import_module(LETTA_MULTI_AGENT_TOOL_MODULE_NAME)
                self.tool.source_code = inspect.getsource(module)
            elif not self.tool.source_code and self.tool.tool_type == ToolType.LETTA_FILE_PERSISTENCE_CORE:
                module = importlib.import_module(LETTA_FILE_PERSISTENCE_TOOL_MODULE_NAME)
                self.tool.source_code = inspect.getsource(module)

            # TypeScript tools do not support agent_state or agent_id injection as function params
            # (these are Python-only features). Instead, agent_id is exposed via LETTA_AGENT_ID env var.
            if self.is_typescript_tool():
                self.inject_agent_state = False
                self.inject_agent_id = False
            else:
                # Check for reserved keyword arguments (Python tools only)
                tool_arguments = parse_function_arguments(self.tool.source_code, self.tool.name)

                # TODO: deprecate this
                # Note: AgentState injection is a legacy feature for Python tools only.
                if "agent_state" in tool_arguments:
                    self.inject_agent_state = True
                else:
                    self.inject_agent_state = False

                self.inject_agent_id = "agent_id" in tool_arguments

            # Always inject Letta client (available as `client` variable in sandbox)
            # For Python: letta_client package
            # For TypeScript: @letta-ai/letta-client package
            self.inject_letta_client = True

            self.is_async_function = self._detect_async_function()
        self._initialized = True

    # Lazily initialize the manager only when needed
    @property
    def sandbox_config_manager(self):
        if self._sandbox_config_manager is None:
            self._sandbox_config_manager = SandboxConfigManager()
        return self._sandbox_config_manager

    @abstractmethod
    async def run(
        self,
        agent_state: Optional[AgentState] = None,
        additional_env_vars: Optional[Dict] = None,
    ) -> ToolExecutionResult:
        """
        Run the tool in a sandbox environment asynchronously.
        Must be implemented by subclasses.
        """
        raise NotImplementedError

    async def promote_staging_files(self, agent_state: Optional[AgentState] = None) -> None:
        """After tool execution, move validated files from .staging/ to agent files dir.

        Sandbox tools that write large output (e.g., query results) can write
        to LETTA_STAGING_DIR instead of returning everything in the tool result.
        This method validates the staged files (size limits, path safety) and
        moves them to the agent's persistent file directory.

        Called by sandbox_tool_executor.py after sandbox.run() returns,
        before the result is returned to the agent. This keeps the promotion
        sandbox-agnostic — any sandbox type that writes to .staging/ gets
        the same promotion.
        """
        if not self.agent_id:
            return

        # Compute paths
        try:
            from letta.settings import file_persistence_settings, settings
            base = file_persistence_settings.agent_files_dir or os.path.join(str(settings.letta_dir), "agent_files")
        except Exception:
            base = str(settings.letta_dir / "agent_files")

        staging_dir = os.path.join(base, self.agent_id, ".staging")
        agent_files_dir = os.path.join(base, self.agent_id)

        if not os.path.isdir(staging_dir):
            return

        # Read size limits (same as file_write, but with higher per-file default)
        _DEFAULT_MAX_FILE_SIZE = 10_000_000  # 10MB (security logs can be large)
        _DEFAULT_MAX_TOTAL_SIZE = 50_000_000  # 50MB
        try:
            from letta.settings import file_persistence_settings as fps
            max_file_size = fps.max_file_size_bytes or _DEFAULT_MAX_FILE_SIZE
            max_total_size = fps.max_total_size_bytes or _DEFAULT_MAX_TOTAL_SIZE
        except Exception:
            max_file_size = _DEFAULT_MAX_FILE_SIZE
            max_total_size = _DEFAULT_MAX_TOTAL_SIZE

        # Compute current total size of agent files dir
        current_total = 0
        for dirpath, dirnames, filenames in os.walk(agent_files_dir):
            # Skip .staging when computing current total
            if ".staging" in dirnames:
                dirnames.remove(".staging")
            for fname in filenames:
                fpath = os.path.join(dirpath, fname)
                try:
                    current_total += os.path.getsize(fpath)
                except OSError:
                    pass

        promoted = 0
        rejected = 0

        for dirpath, dirnames, filenames in os.walk(staging_dir, followlinks=False):
            for fname in filenames:
                src_path = os.path.join(dirpath, fname)

                # v0.16.41 (U-note, defense in depth): the staging dir is
                # owned by the sandbox uid and the server (root) reads and
                # promotes from it. Landlock already denies the sandbox
                # MAKE_SYM/REFER rights (it cannot plant symlinks —
                # confirmed), but promotion ALSO refuses symlinks directly:
                # a symlinked src or an lstat mismatch is rejected, and the
                # rename uses the realpath-validated destination.
                if os.path.islink(src_path) or os.path.islink(dirpath):
                    logger.warning(f"Staging file rejected (symlink): {src_path}")
                    rejected += 1
                    continue
                try:
                    _st = os.lstat(src_path)
                    if not os.path.stat.S_ISREG(_st.st_mode):
                        logger.warning(f"Staging file rejected (not a regular file): {src_path}")
                        rejected += 1
                        continue
                    # Reject MULTI-LINK regular files — on a kernel
                    # without protected_hardlinks, a hardlink to a
                    # root-only file could ride promotion into the agent
                    # dir (the sibling check). Defense in depth.
                    if _st.st_nlink != 1:
                        logger.warning(f"Staging file rejected (multi-link file, st_nlink={_st.st_nlink}): {src_path}")
                        rejected += 1
                        continue
                except OSError:
                    logger.warning(f"Staging file rejected (cannot lstat): {src_path}")
                    rejected += 1
                    continue

                # Compute relative path from staging_dir
                rel_path = os.path.relpath(src_path, staging_dir)

                # Validate path (no .., no absolute, no null bytes)
                if not rel_path or "\0" in rel_path or rel_path.startswith("/") or ".." in rel_path.split(os.sep):
                    logger.warning(f"Staging file rejected (invalid path): {rel_path}")
                    rejected += 1
                    continue

                # Validate resolved path doesn't escape agent files dir
                dst_path = os.path.join(agent_files_dir, rel_path)
                dst_resolved = os.path.realpath(dst_path)
                agent_resolved = os.path.realpath(agent_files_dir)
                if not dst_resolved.startswith(agent_resolved + os.sep) and dst_resolved != agent_resolved:
                    logger.warning(f"Staging file rejected (path escape): {rel_path}")
                    rejected += 1
                    continue

                # Validate per-file size
                try:
                    file_size = os.path.getsize(src_path)
                except OSError:
                    logger.warning(f"Staging file rejected (cannot stat): {rel_path}")
                    rejected += 1
                    continue

                if file_size > max_file_size:
                    logger.warning(
                        f"Staging file rejected (too large: {file_size} > {max_file_size}): {rel_path}"
                    )
                    rejected += 1
                    continue

                # Validate total size after adding
                if current_total + file_size > max_total_size:
                    logger.warning(
                        f"Staging file rejected (total would exceed {max_total_size}): {rel_path}"
                    )
                    rejected += 1
                    continue

                # Move file to agent files dir
                try:
                    # nested staged paths create root-owned parents —
                    # use the shared helper for each component so every dir
                    # is symlink-checked and letta-owned.
                    from letta.helpers.agent_files import ensure_agent_dir

                    _comp = os.path.dirname(dst_path)
                    _accum = agent_files_dir
                    for _part in os.path.relpath(_comp, agent_files_dir).split(os.sep):
                        if not _part or _part == ".staging":
                            _accum = os.path.join(_accum, _part) if _part else _accum
                            continue
                        _accum = os.path.join(_accum, _part)
                        ensure_agent_dir(_accum)
                    os.rename(src_path, dst_path)
                    current_total += file_size
                    promoted += 1
                except ValueError as e:
                    # a symlink/identity refusal is PER-FILE —
                    # reject it and continue, not a whole-tool failure.
                    logger.warning(f"Staging file rejected (SSRF/ownership refusal): {rel_path}: {e}")
                    rejected += 1
                    continue
                except OSError as e:
                    logger.warning(f"Failed to promote staging file {rel_path}: {e}")
                    rejected += 1

        # Clean up staging dir (remove any remaining files)
        try:
            import shutil
            shutil.rmtree(staging_dir, ignore_errors=True)
        except Exception:
            pass

        if promoted or rejected:
            logger.info(
                f"Staging promotion for agent {self.agent_id}: "
                f"{promoted} promoted, {rejected} rejected"
            )

    def is_typescript_tool(self) -> bool:
        """Check if the tool is a TypeScript tool based on source_type."""
        if self.tool and self.tool.source_type:
            return self.tool.source_type == ToolSourceType.typescript or self.tool.source_type == "typescript"
        return False

    def _validate_tool_call_args(self) -> None:
        """v0.16.40.1, review ): the single choke point for argument names.

        Every place the generated script interpolates an argument NAME as code
        (the args_json_schema branch, the coercion block, invoke_function_call,
        the TypeScript generator) draws from self.args — the MODEL-SUPPLIED
        dict. A crafted key was raw code injection into the sandbox script.

        Rules, enforced here before ANY script is generated:
        - reserved params (request_heartbeat, inner_thoughts) are stripped
          defensively (callers normally strip them earlier; this makes the
          choke point safe for every caller);
        - every remaining key must be a str, a valid Python identifier, and
          not a keyword;
        - if the tool's schema declares properties, the key must be one of
          them. Schema-less tools get the identifier check only.
        """
        import keyword

        from letta.constants import REQUEST_HEARTBEAT_PARAM
        from letta.settings import INNER_THOUGHTS_KWARG

        self.args.pop(REQUEST_HEARTBEAT_PARAM, None)
        self.args.pop(INNER_THOUGHTS_KWARG, None)

        properties = None
        try:
            params = (self.tool.json_schema or {}).get("parameters", {})
            if isinstance(params.get("properties"), dict):
                properties = set(params["properties"].keys())
        except (AttributeError, TypeError):
            properties = None

        for name in self.args:
            if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
                raise ValueError(
                    f"Rejected tool call for '{self.tool_name}': argument name "
                    f"{name!r} is not a valid Python identifier"
                )
            if properties is not None and name not in properties:
                raise ValueError(
                    f"Rejected tool call for '{self.tool_name}': argument "
                    f"{name!r} is not declared in the tool's schema"
                )

    @trace_method
    async def generate_execution_script(self, agent_state: Optional[AgentState], wrap_print_with_markers: bool = False) -> str:
        """
        Generate code to run inside of execution sandbox. Serialize the agent state and arguments, call the tool,
        then base64-encode/pickle the result. Constructs the python file (or TypeScript for TS tools).
        """
        await self._init_async()
        # choke point: validate BEFORE either generator branch (Python
        # schema branch, Python coercion block, or TypeScript) runs.
        self._validate_tool_call_args()

        # Route to TypeScript generator for TypeScript tools
        if self.is_typescript_tool():
            return await self._generate_typescript_execution_script(agent_state)
        future_import = False
        schema_code = None

        # The tool source's own leading future imports: spliced mid-file
        # they are a SyntaxError, so they are collected here (via ast, so
        # a docstring, multi-line parentheses, backslash continuations
        # and odd indentation all parse), their semantics re-emitted at
        # the top (annotations flips the future_import flag; any other
        # feature is emitted alongside it), and the embedded source
        # carries them no more.
        extra_future_imports: list[str] = []
        clean_source = self.tool.source_code
        if clean_source:
            import ast as _pyast

            # ast line numbers count \n separators only; a lone-CR
            # source (old Mac line endings, or a docstring ending in
            # \r\n where the parser sees one line) would desync the
            # cut — normalise CR and CRLF to LF before the parse.
            clean_source = clean_source.replace("\r\n", "\n").replace("\r", "\n")
            _cut = (0, 0)  # (line, col) of the first UNconsumed character
            try:
                _tree = _pyast.parse(clean_source)
                _body = list(_tree.body)
                _idx = 0
                # the docstring is dropped ONLY when a future import
                # follows it; a statement sharing the docstring's last
                # line survives (the cut is by end position, not lines)
                if _body and isinstance(_body[0], _pyast.Expr) and isinstance(_body[0].value, _pyast.Constant) and isinstance(_body[0].value.value, str):
                    if len(_body) > 1 and isinstance(_body[1], _pyast.ImportFrom) and _body[1].module == "__future__":
                        _cut = (_body[0].end_lineno, _body[0].end_col_offset)
                    _idx = 1
                for _node in _body[_idx:]:
                    if isinstance(_node, _pyast.ImportFrom) and _node.module == "__future__":
                        _features = ", ".join(a.name for a in _node.names)
                        _stmt = f"from __future__ import {_features}"
                        if _features == "annotations":
                            future_import = True
                        else:
                            extra_future_imports.append(_stmt)
                        _cut = (_node.end_lineno, _node.end_col_offset)
                        continue
                    break
            except SyntaxError:
                _cut = (0, 0)
            if _cut[0]:
                # ast line numbers count \n separators only; splitlines()
                # also splits on \x0c / \x1c / UU+2028 inside a docstring
                # and desyncs the cut. end_col_offset is a UTF-8 BYTE
                # offset, so the cut line is sliced by bytes.
                _lines = clean_source.split(chr(10))
                _cut_line = _lines[_cut[0] - 1]
                _tail_bytes = _cut_line.encode("utf-8")[_cut[1]:]
                _tail = _tail_bytes.decode("utf-8").lstrip()
                if _tail.startswith(";"):
                    _tail = _tail[1:].lstrip()
                _rest = "\n".join(_lines[_cut[0]:])
                clean_source = (_tail + "\n" + _rest).lstrip("\n")

        if self.tool.args_json_schema:
            # Add schema code if available
            schema_code = add_imports_and_pydantic_schemas_for_args(self.tool.args_json_schema)
            if "from __future__ import annotations" in schema_code:
                schema_code = schema_code.replace("from __future__ import annotations", "").lstrip()
                future_import = True

            # Initialize arguments
            args_schema = generate_model_from_args_json_schema(self.tool.args_json_schema)
            tool_args = f"args_object = {args_schema.__name__}(**{self.args})\n"
            for param in self.args:
                tool_args += f"{param} = args_object.{param}\n"
        else:
            tool_args = ""
            for param in self.args:
                tool_args += self.initialize_param(param, self.args[param])

        agent_state_pickle = pickle.dumps(agent_state) if self.inject_agent_state else None
        agent_id = agent_state.id if agent_state else None

        code = self._render_sandbox_code(
            future_import=future_import,
            inject_agent_state=self.inject_agent_state,
            inject_letta_client=self.inject_letta_client,
            inject_agent_id=self.inject_agent_id,
            schema_imports=schema_code or "",
            agent_state_pickle=agent_state_pickle,
            agent_id=agent_id,
            tool_args=tool_args,
            tool_source_code=clean_source,
            extra_future_imports=extra_future_imports,
            local_sandbox_result_var_name=self.LOCAL_SANDBOX_RESULT_VAR_NAME,
            invoke_function_call=self.invoke_function_call(),
            wrap_print_with_markers=wrap_print_with_markers,
            start_marker=self.LOCAL_SANDBOX_RESULT_START_MARKER,
            use_top_level_await=self.use_top_level_await(),
        )
        return code

    def _render_sandbox_code(
        self,
        *,
        future_import: bool,
        inject_agent_state: bool,
        inject_letta_client: bool,
        inject_agent_id: bool,
        schema_imports: str,
        extra_future_imports: list[str] | None = None,
        agent_state_pickle: bytes | None,
        agent_id: str | None,
        tool_args: str,
        tool_source_code: str,
        local_sandbox_result_var_name: str,
        invoke_function_call: str,
        wrap_print_with_markers: bool,
        start_marker: bytes,
        use_top_level_await: bool,
    ) -> str:
        lines: list[str] = []
        if future_import:
            lines.append("from __future__ import annotations")
        for extra in extra_future_imports or ():
            if extra != "from __future__ import annotations":
                lines.append(extra)
        lines.extend(
            [
                "from typing import *",
                "import pickle",
                "import json as _letta_json",
                "import sys",
                "import base64",
                "import struct",
                "import hashlib",
            ]
        )
        if self.is_async_function:
            lines.append("import asyncio")

        if inject_agent_state:
            lines.extend(["import letta", "from letta import *"])

        # Import Letta client if available (wrapped in try/except for sandboxes without letta_client installed)
        if inject_letta_client:
            lines.extend(
                [
                    "try:",
                    "    from letta_client import Letta",
                    "except ImportError:",
                    "    Letta = None",
                ]
            )

        if schema_imports:
            lines.append(schema_imports.rstrip())

        if agent_state_pickle is not None:
            lines.append(f"agent_state = pickle.loads({repr(agent_state_pickle)})")
        else:
            lines.append("agent_state = None")

        # Initialize Letta client if needed (client is always available as a variable, may be None)
        if inject_letta_client:
            lines.extend(
                [
                    "# Initialize Letta client for tool execution",
                    "import os",
                    "client = None",
                    "if Letta is not None and os.getenv('LETTA_API_KEY'):",
                    "    # Check letta_client version to use correct parameter name",
                    "    from packaging import version as pkg_version",
                    "    import letta_client as lc_module",
                    "    lc_version = pkg_version.parse(lc_module.__version__)",
                    "    if lc_version < pkg_version.parse('1.0.0'):",
                    "        client = Letta(",
                    "            token=os.getenv('LETTA_API_KEY')",
                    "        )",
                    "    else:",
                    "        client = Letta(",
                    "            api_key=os.getenv('LETTA_API_KEY')",
                    "        )",
                ]
            )

        # Set agent_id if needed
        if inject_agent_id:
            if agent_id:
                lines.append(f"agent_id = {repr(agent_id)}")
            else:
                lines.append("agent_id = None")

        if tool_args:
            lines.append(tool_args.rstrip())

        if tool_source_code:
            # the tool source's leading future imports were collected and
            # re-emitted at the top (see generate_execution_script) — a
            # mid-file future import would be a SyntaxError
            lines.append(tool_source_code.rstrip())

        # the in-sandbox coercion block is REMOVED.
        # The agent loops now canonicalize arguments server-side BEFORE the
        # policy/canary/approval checks, and the sandbox receives already-
        # typed values rendered by the serializer. A retained in-sandbox
        # rewriter could re-decode a value the policy already approved —
        # the bypass mechanism, one layer down. The one remaining
        # server-side coercion (tool_manager, in-process builtin tools) is
        # annotated-typed and feeds no policy checks.

        if not self.is_async_function:
            # sync variant
            lines.append(f"_function_result = {invoke_function_call}")
            lines.extend(
                [
                    "try:",
                    "    from pydantic import BaseModel, ConfigDict",
                    "    from typing import Any",
                    "",
                    "    class _TempResultWrapper(BaseModel):",
                    "        model_config = ConfigDict(arbitrary_types_allowed=True)",
                    "        result: Any",
                    "",
                    "    _wrapped = _TempResultWrapper(result=_function_result)",
                    "    _serialized_result = _wrapped.model_dump()['result']",
                    "except ImportError:",
                    '    print("Pydantic not available in sandbox environment, falling back to string conversion")',
                    "    _serialized_result = str(_function_result)",
                    "except Exception as e:",
                    '    print(f"Failed to serialize result with Pydantic wrapper: {e}")',
                    "    _serialized_result = str(_function_result)",
                    "",
                    "if agent_state is not None:",
                    "    try:",
                    "        _letta_agent_state_payload = agent_state.model_dump(mode='json')",
                    "    except Exception:",
                    "        _letta_agent_state_payload = None",
                    "else:",
                    "    _letta_agent_state_payload = None",
                    f"{local_sandbox_result_var_name} = {{",
                    '    "results": _serialized_result,',
                    '    "agent_state": _letta_agent_state_payload',
                    "}",
                    f"{local_sandbox_result_var_name}_pkl = _letta_json.dumps({local_sandbox_result_var_name}, default=str).encode('utf-8')",
                ]
            )
        else:
            # async variant
            lines.extend(
                [
                    "async def _async_wrapper():",
                    f"    _function_result = await {invoke_function_call}",
                    "    try:",
                    "        from pydantic import BaseModel, ConfigDict",
                    "        from typing import Any",
                    "",
                    "        class _TempResultWrapper(BaseModel):",
                    "            model_config = ConfigDict(arbitrary_types_allowed=True)",
                    "            result: Any",
                    "",
                    "        _wrapped = _TempResultWrapper(result=_function_result)",
                    "        _serialized_result = _wrapped.model_dump()['result']",
                    "    except ImportError:",
                    '        print("Pydantic not available in sandbox environment, falling back to string conversion")',
                    "        _serialized_result = str(_function_result)",
                    "    except Exception as e:",
                    '        print(f"Failed to serialize result with Pydantic wrapper: {e}")',
                    "        _serialized_result = str(_function_result)",
                    "",
                    "    if agent_state is not None:",
                    "        try:",
                    "            _letta_agent_state_payload = agent_state.model_dump(mode='json')",
                    "        except Exception:",
                    "            _letta_agent_state_payload = None",
                    "    else:",
                    "        _letta_agent_state_payload = None",
                    "    return {",
                    '        "results": _serialized_result,',
                    '        "agent_state": _letta_agent_state_payload',
                    "    }",
                ]
            )
            if use_top_level_await:
                lines.append(f"{local_sandbox_result_var_name} = await _async_wrapper()")
            else:
                lines.append(f"{local_sandbox_result_var_name} = asyncio.run(_async_wrapper())")
            lines.append(
                f"{local_sandbox_result_var_name}_pkl = _letta_json.dumps({local_sandbox_result_var_name}, default=str).encode('utf-8')"
            )

        if wrap_print_with_markers:
            lines.extend(
                [
                    f"data_checksum = hashlib.md5({local_sandbox_result_var_name}_pkl).hexdigest().encode('ascii')",
                    f"{local_sandbox_result_var_name}_msg = (",
                    f"  {repr(start_marker)} +",
                    f"  struct.pack('>I', len({local_sandbox_result_var_name}_pkl)) +",
                    "  data_checksum +",
                    f"  {local_sandbox_result_var_name}_pkl",
                    ")",
                    f"sys.stdout.buffer.write({local_sandbox_result_var_name}_msg)",
                    "sys.stdout.buffer.flush()",
                ]
            )
        else:
            lines.append(f"base64.b64encode({local_sandbox_result_var_name}_pkl).decode('utf-8')")

        return "\n".join(lines) + "\n"

    async def _generate_typescript_execution_script(self, agent_state: Optional[AgentState]) -> str:
        """
        Generate TypeScript code to run inside of execution sandbox.

        TypeScript tools:
        - Do NOT support agent_state injection (stateless)
        - agent_id is available via process.env.LETTA_AGENT_ID
        - Return JSON-serialized results instead of pickle
        - Require explicit json_schema (no docstring parsing)
        """
        from letta.services.tool_sandbox.typescript_generator import generate_typescript_execution_script

        return generate_typescript_execution_script(
            tool_name=self.tool.name,
            tool_source_code=self.tool.source_code,
            args=self.args,
            json_schema=self.tool.json_schema,
        )

    def initialize_param(self, name: str, raw_value: JsonValue) -> str:
        """
        Produce code for initializing a single parameter in the generated script.
        """
        params = self.tool.json_schema["parameters"]["properties"]
        spec = params.get(name)
        if spec is None:
            # Possibly an extra param like 'self' that we ignore
            return ""

        param_type = spec.get("type")
        if param_type is None and spec.get("parameters"):
            param_type = spec["parameters"].get("type")

        value = convert_param_to_str_value(param_type, raw_value)
        return f"{name} = {value}\n"

    def invoke_function_call(self) -> str:
        """
        Generate the function call code string with the appropriate arguments.
        """
        kwargs = []
        for name in self.args:
            if name in self.tool.json_schema["parameters"]["properties"]:
                kwargs.append(name)

        param_list = [f"{arg}={arg}" for arg in kwargs]

        # Add reserved keyword arguments
        if self.inject_agent_state:
            param_list.append("agent_state=agent_state")

        # Note: client is always available as a variable in the sandbox scope
        # Tools should access it directly rather than receiving it as a parameter

        if self.inject_agent_id:
            param_list.append("agent_id=agent_id")

        params = ", ".join(param_list)
        # v0.16.44 security fix: the call line interpolates the tool name
        # into sandbox source — refuse to generate it for a name that is
        # not a Python identifier (the schema and manager layers already
        # refuse at write time; this is the generation-time backstop, so
        # a name stored before the rule or slipped past a path still
        # cannot reach generated code).
        import keyword

        _name = self.tool.name
        if not isinstance(_name, str) or not _name.isidentifier() or keyword.iskeyword(_name):
            raise ValueError(
                f"Refusing to generate the sandbox call line: tool name {_name!r} is not a Python identifier"
            )
        func_call_str = _name + "(" + params + ")"
        return func_call_str

    def _detect_async_function(self) -> bool:
        """
        Detect if the tool function is an async function by examining its source code.
        Uses AST parsing to reliably detect 'async def' declarations.
        """
        import ast

        try:
            tree = ast.parse(self.tool.source_code)

            for node in ast.walk(tree):
                if isinstance(node, ast.AsyncFunctionDef) and node.name == self.tool.name:
                    return True
            return False
        except Exception:
            return False

    def use_top_level_await(self) -> bool:
        """
        Determine if this sandbox environment supports top-level await.
        Should be overridden by subclasses to return True for environments
        with running event loops (like E2B), False for local execution.
        """
        return False  # Default to False for local execution

    async def _gather_env_vars(
        self, agent_state: AgentState | None, additional_env_vars: dict[str, str] | None, sbx_id: str, is_local: bool
    ):
        """
        Gather environment variables with proper layering:
        1. Allowlisted OS variables (for local sandboxes only) — v0.16.38:
           local sandboxes NO LONGER inherit the server environment. An
           allowlist, not a denylist: denylists fail open on the next secret
           someone adds. HOME and TMPDIR are set per-execution at spawn
           (landlock_sandbox.py), not inherited.
        2. Global sandbox env vars from DB (always included)
        3. Provided sandbox env vars (agent-scoped, override global on key collision)
        4. Agent state env vars
        5. Additional runtime env vars (highest priority)

        After layering, values equal to server credentials (password, PG URI,
        encryption key) are scrubbed from every channel (v0.16.38) — an
        operator putting the password into a sandbox env var reopens
        otherwise.
        """
        from letta.security.server_credentials import scrub_sensitive_env

        local_allowlist = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "SSL_CERT_FILE", "SSL_CERT_DIR")
        env = {k: os.environ[k] for k in local_allowlist if k in os.environ} if is_local else {}

        # the egress rule: a corporate proxy / TLS-inspecting CA reaches
        # tools ONLY through the admin's sandbox-config rows and this
        # server allowlist. Every app-reachable layer — agent env vars,
        # provided sandbox env vars (agent secrets), additional runtime
        # env vars (Modal) — gets both families stripped, because those
        # layers are writable by app or agent code and would otherwise
        # override the admin's egress posture.
        from letta.security.interpreter_env import egress_env_dropped_keys, interpreter_env_dropped_keys

        # Always fetch and include global sandbox env vars from DB
        global_env_vars = await self.sandbox_config_manager.get_sandbox_env_vars_as_dict_async(
            sandbox_config_id=sbx_id, actor=self.user, limit=None
        )
        env.update(global_env_vars)

        # Override with provided sandbox env vars (agent secrets arrive
        # here too) — stripped like the agent layer
        if self.provided_sandbox_env_vars:
            provided = dict(self.provided_sandbox_env_vars)
            provided_dropped = set(egress_env_dropped_keys(provided)) | set(interpreter_env_dropped_keys(provided))
            for k in provided_dropped:
                provided.pop(k, None)
            if provided_dropped:
                logger.info("tool sandbox env: dropped refused keys from the provided env layer: %s", ", ".join(sorted(provided_dropped)))
            env.update(provided)

        # Override with agent state env vars. An app's own env layer is
        # refused egress and code-loading keys at write time; the strip
        # here is the backstop (rows written before the rule).
        if agent_state:
            agent_env = agent_state.get_agent_env_vars_as_dict()
            agent_dropped = set(egress_env_dropped_keys(agent_env)) | set(interpreter_env_dropped_keys(agent_env))
            for k in agent_dropped:
                agent_env.pop(k, None)
            if agent_dropped:
                logger.info("tool sandbox env: dropped refused keys from the agent env layer: %s", ", ".join(sorted(agent_dropped)))
            env.update(agent_env)

        # Override with additional runtime env vars (Modal) — stripped
        # the same way
        if additional_env_vars:
            additional = dict(additional_env_vars)
            additional_dropped = set(egress_env_dropped_keys(additional)) | set(interpreter_env_dropped_keys(additional))
            for k in additional_dropped:
                additional.pop(k, None)
            if additional_dropped:
                logger.info("tool sandbox env: dropped refused keys from the runtime env layer: %s", ", ".join(sorted(additional_dropped)))
            env.update(additional)

        # v0.16.44 security fix: drop the interpreter-influence families
        # from the tool environment, after every layer. These keys change
        # how a Python/Node process starts or which code it loads, and a
        # stored row can carry them even though the write routes now
        # refuse them — so the strip here is authoritative. The key list
        # lives in letta.security.interpreter_env (one source for the
        # write refusals and this strip). Key names are logged once per
        # run; values never.
        # the final strip is CODE-LOADING only, over every layer: egress
        # keys written by an admin on the sandbox-config env survive so
        # granted tools get working egress (a corporate proxy, a
        # TLS-inspecting CA). The server allowlist above carries the
        # operator's own SSL_CERT_FILE/SSL_CERT_DIR for the same reason.
        from letta.security.interpreter_env import code_loading_env_dropped_keys, credential_env_dropped_keys

        dropped = code_loading_env_dropped_keys(env)
        for k in dropped:
            env.pop(k, None)
        cred_dropped = credential_env_dropped_keys(env)
        for k in cred_dropped:
            env.pop(k, None)
        if dropped or cred_dropped:
            logger.info(
                "tool sandbox env: dropped refused keys: %s",
                ", ".join(sorted(set(dropped) | set(cred_dropped))),
            )

        # v0.16.41: DNS-over-TCP by default. The seccomp socket-family
        # filter denies SOCK_DGRAM (UDP) for network-enabled tools, and
        # glibc resolver uses UDP by default — without this, every
        # hostname-using network tool breaks. RES_OPTIONS=use-vc forces
        # the TCP resolver path. RES_OPTIONS is also in the final
        # code-loading strip (it reconfigures the resolver), so NO env
        # layer — agent, provided, additional, or an admin sandbox-config
        # row — can set it before this default is applied; the strip
        # removes it and this default is what ships.
        if "RES_OPTIONS" not in env:
            env["RES_OPTIONS"] = "use-vc"

        # Inject agent, project, and tool IDs as environment variables
        if self.agent_id:
            env["LETTA_AGENT_ID"] = self.agent_id
            # Compute agent files directory and staging directory
            try:
                from letta.settings import file_persistence_settings, settings
                base = file_persistence_settings.agent_files_dir or os.path.join(str(settings.letta_dir), "agent_files")
            except Exception:
                base = str(settings.letta_dir / "agent_files")
            agent_files_dir = os.path.join(base, self.agent_id)
            # the creation/enforcement moved to
            # ensure_agent_dir(), called from landlock_sandbox before
            # .staging is made (this method has no mkdir and runs BEFORE
            # the dir exists on a new agent's first run — its earlier
            # chown attempt here was dead code that swallowed
            # FileNotFoundError).
            env["LETTA_AGENT_FILES_DIR"] = agent_files_dir
            env["LETTA_STAGING_DIR"] = os.path.join(agent_files_dir, ".staging")
        if self.project_id:
            env["LETTA_PROJECT_ID"] = self.project_id
        env["LETTA_TOOL_ID"] = self.tool_id

        # Filter out None values to prevent subprocess errors
        env = {k: v for k, v in env.items() if v is not None}

        # v0.16.38: scrub credential-valued variables from every channel
        env = scrub_sensitive_env(env)

        # the credential NAMES are stripped too: scrub_sensitive_env
        # checks the VALUES, so a variable named after a server
        # credential would survive if its value did not match. The
        # write-time refusal stops a new one; this stops a row stored
        # before that rule existed.
        from letta.security.server_credentials import strip_credential_env_names

        env = strip_credential_env_names(env)

        return env
