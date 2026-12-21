import asyncio
import json
from typing import Any, Dict, List, Literal, Optional

from letta.log import get_logger
from letta.otel.tracing import trace_method
from letta.schemas.agent import AgentState
from letta.schemas.sandbox_config import SandboxConfig
from letta.schemas.tool import Tool
from letta.schemas.tool_execution_result import ToolExecutionResult
from letta.schemas.user import User
from letta.services.agent_manager import AgentManager
from letta.services.block_manager import BlockManager
from letta.services.message_manager import MessageManager
from letta.services.passage_manager import PassageManager
from letta.services.run_manager import RunManager
from letta.services.tool_executor.tool_executor_base import ToolExecutor
from letta.settings import tool_settings

logger = get_logger(__name__)


async def _load_policy_for_state(agent_state: "AgentState", actor=None):
    """Load the agent's tool-call policy into a fresh checker.

    Uses the same loader as the agent loop (fail-closed), scoped to the
    requesting actor's organization. Returns the checker. Kept as a
    thin wrapper so tests can patch one name; the shim is shared with
    the other direct-call paths (letta/security/direct_tool_policy.py).
    """
    from letta.security.direct_tool_policy import load_policy_for_state

    return await load_policy_for_state(agent_state, actor)


async def _audit_sandbox_tool_denied(agent_state, actor, tool_name: str, detail: str, attribution=None) -> None:
    """Record a tool_denied audit event for a sandbox-path refusal or
    downgrade — the same denial type the interactive loop's policy
    checkpoints record, applied to the sandbox tools."""
    try:
        from letta.security.audit import AuditLogger
        from letta.security.audit_helpers import log_tool_denied

        await log_tool_denied(
            AuditLogger(), getattr(agent_state, "id", None), actor, tool_name, detail, None, None,
            attribution=attribution,
        )
    except Exception:
        logger.warning("Failed to record the sandbox tool denial", exc_info=True)


def _resolve_pinned(target_url: str) -> str:
    """Resolve target_url and pin the connection to ONE public address
    (the smallest), judged by the shared egress helper: a rebinding
    answer encoding an internal address (NAT64/compat/mapped forms
    included) cannot be pinned."""
    import ipaddress
    import socket
    from urllib.parse import urlparse

    from letta.helpers.url_validation import is_public_for_egress

    p = urlparse(target_url)
    host = p.hostname
    port = p.port or (443 if p.scheme == "https" else 80)
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips = {ai[4][0] for ai in infos}
    # sort with a version key first: IPv4 and IPv6 objects don't compare
    # (a bare sorted raises TypeError on the mixed answers most large
    # sites return); the first public IPv4 wins, matching the other
    # pinning sites
    public = sorted(
        (ipaddress.ip_address(ip) for ip in ips if is_public_for_egress(ip)),
        key=lambda a: (a.version, int(a)),
    )
    if not public:
        raise ValueError(f"URL resolves to no public IP: {host}")
    return str(public[0])


def _make_pinned_adapter(pinned_ip, orig_host, scheme, http_adapter_cls):
    """module-level factory for the per-request pinning adapter.

    The HTTPS pool dials pinned_ip (via _dns_host) but keeps orig_host for
    SNI + certificate hostname checking (server_hostname). The HTTP pool
    dials pinned_ip too. Per-request — no global state."""
    from urllib3.connection import HTTPConnection, HTTPSConnection

    class _HTTPSConn(HTTPSConnection):
        _pinned_ip_addr = pinned_ip
        _orig_hostname = orig_host

        def _new_conn(self2):
            # fix: server_hostname must be set ON THE CONNECTION
            # before _new_conn runs — urllib3's connect() reads it for
            # SNI and certificate verification. The broken form set it
            # on the returned socket, where no such attribute exists, so
            # the IP was used for SNI/cert (the reviewer's reproduction).
            self2._dns_host = self2._pinned_ip_addr
            self2.server_hostname = self2._orig_hostname
            return HTTPSConnection._new_conn(self2)

    class _HTTPConn(HTTPConnection):
        _pinned_ip_addr = pinned_ip

        def _new_conn(self2):
            self2._dns_host = self2._pinned_ip_addr
            return HTTPConnection._new_conn(self2)

    cls = _HTTPSConn if scheme == "https" else _HTTPConn

    class _PinnedAdapter(http_adapter_cls):
        # the REAL signatures — requests 2.32 calls
        # get_connection_with_tls_context(request, verify, proxies, cert).
        def get_connection_with_tls_context(self, request, verify, proxies=None, cert=None):
            pool = super().get_connection_with_tls_context(request, verify, proxies=proxies, cert=cert)
            pool.ConnectionCls = cls
            return pool

        # HTTPAdapter.get_connection takes only (url, proxies).
        def get_connection(self, url, proxies=None):
            pool = super().get_connection(url, proxies=proxies)
            pool.ConnectionCls = cls
            return pool

    return _PinnedAdapter()


class LettaBuiltinToolExecutor(ToolExecutor):
    """Executor for built in Letta tools."""

    def __init__(
        self,
        message_manager: MessageManager,
        agent_manager: AgentManager,
        block_manager: BlockManager,
        run_manager: RunManager,
        passage_manager: PassageManager,
        actor: User,
        attribution=None,
    ):
        # the request's audit attribution — REQUIRED: the sandbox policy
        # audit events carry it
        if attribution is None:
            raise ValueError("attribution is required: the sandbox audit events carry it")
        super().__init__(message_manager, agent_manager, block_manager, run_manager, passage_manager, actor)
        self.attribution = attribution

    @trace_method
    async def execute(
        self,
        function_name: str,
        function_args: dict,
        tool: Tool,
        actor: User,
        agent_state: Optional[AgentState] = None,
        sandbox_config: Optional[SandboxConfig] = None,
        sandbox_env_vars: Optional[Dict[str, Any]] = None,
    ) -> ToolExecutionResult:
        function_map = {
            "run_code": self.run_code,
            "run_code_with_tools": self.run_code_with_tools,
            "web_search": self.web_search,
            "fetch_webpage": self.fetch_webpage,
        }

        if function_name not in function_map:
            raise ValueError(f"Unknown function: {function_name}")

        # Execute the appropriate function
        function_args_copy = function_args.copy()  # Make a copy to avoid modifying the original
        function_response = await function_map[function_name](agent_state=agent_state, **function_args_copy)

        # Built-ins that already produce a result object (e.g. the
        # sandbox tools) carry their own status — pass it through
        # unchanged rather than wrapping it as a successful payload.
        if isinstance(function_response, ToolExecutionResult):
            return function_response

        return ToolExecutionResult(
            status="success",
            func_return=function_response,
            agent_state=agent_state,
        )

    @staticmethod
    def _build_tool_wrappers(agent_state: "AgentState") -> str:
        """The sandbox wrapper set for the agent's tools.

        Agent-to-agent messaging is disabled: the multi-agent tools get NO
        wrapper, so the sandbox cannot call them at all (not even through
        the per-agent run endpoint). An ordinary tool's wrapper is
        unchanged.

        A helper so the wrapper set is testable without the E2B sandbox.
        """
        from letta.schemas.enums import ToolType
        from letta.security.agent_to_agent_gate import is_multi_agent_tool

        source = ""
        if not (agent_state and agent_state.tools):
            return source

        for tool in agent_state.tools:
            if is_multi_agent_tool(tool.name, tool.tool_type):
                continue
            if tool.tool_type == ToolType.CUSTOM and tool.source_code:
                # simply append the source code of the tool
                # TODO: can get rid of this option
                source += tool.source_code + "\n\n"
            else:
                # invoke the tool through the client
                # raises an error if LETTA_API_KEY or other envs not set
                tool_lines = [
                    f"def {tool.name}(**kwargs):",
                    "    if not os.getenv('LETTA_API_KEY'):",
                    "        raise ValueError('LETTA_API_KEY is not set')",
                    "    if not os.getenv('LETTA_AGENT_ID'):",
                    "        raise ValueError('LETTA_AGENT_ID is not set')",
                    f"    result = client.agents.tools.run(agent_id=os.getenv('LETTA_AGENT_ID'), tool_name='{tool.name}', args=kwargs)",
                    "    if result.status == 'success':",
                    "        return result.func_return",
                    "    else:",
                    "        raise ValueError(result.stderr)",
                ]
                source += "\n".join(tool_lines) + "\n\n"
        return source

    async def run_code_with_tools(self, agent_state: "AgentState", code: str) -> ToolExecutionResult:
        # The gate runs FIRST — before anything touches the E2B dependency —
        # so a restrictive-policy agent gets the named refusal and its
        # tool_denied audit event on every deployment, including ones
        # without the cloud-tool-sandbox extra installed.
        from letta.security.policy_gate import RESTRICTIVE_MESSAGE, policy_is_restrictive
        from letta.utils import get_friendly_error_msg

        # Sandbox code can invoke the agent's other tools (custom tool
        # source is pasted in; the rest go through the per-agent run
        # endpoint) without a per-call policy evaluation. When the
        # agent's policy restricts tool calls — or cannot be loaded —
        # the sandbox is not created at all.
        try:
            checker = await _load_policy_for_state(agent_state, getattr(self, "actor", None))
        except Exception:
            from letta.security.policy import PolicyChecker

            checker = PolicyChecker()
            checker.deny_all = True

        if policy_is_restrictive(
            checker,
            getattr(agent_state, "tool_rules", None),
            arg_validation_mode=getattr(agent_state, "arg_validation_mode", None),
        ):
            await _audit_sandbox_tool_denied(agent_state, getattr(self, "actor", None), "run_code_with_tools", RESTRICTIVE_MESSAGE, attribution=self.attribution)
            refusal = ToolExecutionResult(
                status="error",
                func_return=RESTRICTIVE_MESSAGE,
                agent_state=agent_state,
            )
            refusal._refusal_reason = RESTRICTIVE_MESSAGE
            return refusal

        try:
            from e2b_code_interpreter import AsyncSandbox
        except ImportError as e:
            logger.warning("e2b_code_interpreter unavailable: %s", type(e).__name__)
            return ToolExecutionResult(
                status="error",
                func_return="run_code_with_tools needs the E2B sandbox, which is not available in this deployment (the `cloud-tool-sandbox` extra is not installed)",
                agent_state=agent_state,
            )

        if tool_settings.e2b_api_key is None:
            return ToolExecutionResult(
                status="error",
                func_return="run_code_with_tools needs the E2B sandbox, which is not available in this deployment (E2B_API_KEY is not set)",
                agent_state=agent_state,
            )

        env = {"LETTA_AGENT_ID": agent_state.id}
        env.update(agent_state.get_agent_env_vars_as_dict())
        # The same credential hygiene as the sandboxed executors: server-
        # credential variable names are stripped from every layer here —
        # agent env vars could carry rows written before the write-time
        # refusal existed.
        from letta.security.interpreter_env import credential_env_dropped_keys
        from letta.security.server_credentials import strip_credential_env_names

        env = strip_credential_env_names(env)
        for _k in credential_env_dropped_keys(env):
            env.pop(_k, None)

        # Create the sandbox, using template if configured (similar to tool_execution_sandbox.py)
        if tool_settings.e2b_sandbox_template_id:
            sbx = await AsyncSandbox.create(tool_settings.e2b_sandbox_template_id, api_key=tool_settings.e2b_api_key, envs=env)
        else:
            sbx = await AsyncSandbox.create(api_key=tool_settings.e2b_api_key, envs=env)

        tool_source_code = ""
        lines = []

        # initialize the letta client
        lines.extend(
            [
                "# Initialize Letta client for tool execution",
                "import os",
                "from letta_client import Letta",
                "client = None",
                "if os.getenv('LETTA_API_KEY'):",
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
        tool_source_code = "\n".join(lines) + "\n"
        # Inject source code from agent's tools to enable programmatic tool calling
        # This allows Claude to compose tools in a single code execution, e.g.:
        #   run_code("result = add(multiply(4, 5), 6)")
        tool_source_code += self._build_tool_wrappers(agent_state)

        params = {"code": tool_source_code + code}

        execution = await sbx.run_code(**params)

        # Parse results similar to e2b_sandbox.py
        if execution.results:
            func_return = execution.results[0].text if hasattr(execution.results[0], "text") else str(execution.results[0])
        elif execution.error:
            func_return = get_friendly_error_msg(
                function_name="run_code_with_tools", exception_name=execution.error.name, exception_message=execution.error.value
            )
            execution.logs.stderr.append(execution.error.traceback)
        else:
            func_return = None

        return json.dumps(
            {
                "status": "error" if execution.error else "success",
                "func_return": func_return,
                "stdout": execution.logs.stdout,
                "stderr": execution.logs.stderr,
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _inject_tool_source(code: str, agent_state: "AgentState") -> str:
        """Prepend the agent's tools' source to the sandbox code.

        Agent-to-agent messaging is disabled: the multi-agent tools'
        source is NOT injected, so the sandbox code cannot call them at
        all (not even by name). An ordinary tool's source is injected
        unchanged.

        A helper so the injected source is testable without the E2B
        sandbox.
        """
        if not (agent_state and agent_state.tools):
            return code

        from letta.security.agent_to_agent_gate import is_multi_agent_tool

        tool_source_code = ""
        for tool in agent_state.tools:
            if is_multi_agent_tool(tool.name, tool.tool_type):
                continue
            if tool.source_code:
                tool_source_code += tool.source_code + "\n\n"
        if tool_source_code:
            return tool_source_code + code
        return code

    async def run_code(self, agent_state: "AgentState", code: str, language: Literal["python", "js", "ts", "r", "java"]) -> str:
        # The no-injection decision runs FIRST — before anything touches the
        # E2B dependency — so the downgrade and its audit are decided on
        # every deployment, including ones without the extra installed.
        from letta.security.direct_tool_policy import SANDBOX_NO_INJECTION_MESSAGE
        from letta.security.policy_gate import policy_is_restrictive

        # Pasted tool source lets sandbox code reach the agent's other
        # tools without a per-call policy evaluation. When the agent's
        # policy restricts tool calls — or cannot be loaded — the code
        # still runs, but with no tool source injected.
        inject_tools = True
        try:
            checker = await _load_policy_for_state(agent_state, getattr(self, "actor", None))
        except Exception:
            from letta.security.policy import PolicyChecker

            checker = PolicyChecker()
            checker.deny_all = True
        if policy_is_restrictive(
            checker,
            getattr(agent_state, "tool_rules", None),
            arg_validation_mode=getattr(agent_state, "arg_validation_mode", None),
        ):
            inject_tools = False
            # The deployment-default loop detection alone is a posture,
            # not a refusal: downgrading run_code for it records no
            # denial event (the default-downgrade noise the notice
            # promises not to make). Every other restrictive reason is a
            # real refusal and still audits.
            _real_refusal = policy_is_restrictive(
                checker,
                getattr(agent_state, "tool_rules", None),
                ignore_default_loop_detection=True,
                arg_validation_mode=getattr(agent_state, "arg_validation_mode", None),
            )
            if _real_refusal:
                await _audit_sandbox_tool_denied(agent_state, getattr(self, "actor", None), "run_code", SANDBOX_NO_INJECTION_MESSAGE, attribution=self.attribution)

        try:
            from e2b_code_interpreter import AsyncSandbox
        except ImportError as e:
            logger.warning("e2b_code_interpreter unavailable: %s", type(e).__name__)
            return json.dumps(
                {
                    "status": "error",
                    "func_return": "run_code needs the E2B sandbox, which is not available in this deployment (the `cloud-tool-sandbox` extra is not installed)",
                    "stdout": [],
                    "stderr": [],
                },
                ensure_ascii=False,
            )

        if tool_settings.e2b_api_key is None:
            return json.dumps(
                {
                    "status": "error",
                    "func_return": "run_code needs the E2B sandbox, which is not available in this deployment (E2B_API_KEY is not set)",
                    "stdout": [],
                    "stderr": [],
                },
                ensure_ascii=False,
            )

        # Create the sandbox, using template if configured (similar to tool_execution_sandbox.py)
        if tool_settings.e2b_sandbox_template_id:
            sbx = await AsyncSandbox.create(tool_settings.e2b_sandbox_template_id, api_key=tool_settings.e2b_api_key)
        else:
            sbx = await AsyncSandbox.create(api_key=tool_settings.e2b_api_key)

        # Inject source code from agent's tools to enable programmatic tool calling
        # This allows Claude to compose tools in a single code execution, e.g.:
        #   run_code_with_tools("result = add(multiply(4, 5), 6)")
        # Skipped when the agent's tool policy restricts tool calls: no
        # tool source enters the sandbox on that path.
        if inject_tools and language == "python":
            code = self._inject_tool_source(code, agent_state)

        params = {"code": code}
        if language != "python":
            # Leave empty for python
            params["language"] = language

        res = self._llm_friendly_result(await sbx.run_code(**params))
        return json.dumps(res, ensure_ascii=False)

    def _llm_friendly_result(self, res):
        out = {
            "results": [r.text if hasattr(r, "text") else str(r) for r in res.results],
            "logs": {
                "stdout": getattr(res.logs, "stdout", []),
                "stderr": getattr(res.logs, "stderr", []),
            },
        }
        err = getattr(res, "error", None)
        if err is not None:
            out["error"] = err
        return out

    @trace_method
    async def web_search(
        self,
        agent_state: "AgentState",
        query: str,
        num_results: int = 10,
        category: Optional[
            Literal["company", "research paper", "news", "pdf", "github", "tweet", "personal site", "linkedin profile", "financial report"]
        ] = None,
        include_text: bool = False,
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        start_published_date: Optional[str] = None,
        end_published_date: Optional[str] = None,
        user_location: Optional[str] = None,
    ) -> str:
        """
        Search the web using Exa's AI-powered search engine and retrieve relevant content.

        Args:
            query: The search query to find relevant web content
            num_results: Number of results to return (1-100)
            category: Focus search on specific content types
            include_text: Whether to retrieve full page content (default: False, only returns summary and highlights)
            include_domains: List of domains to include in search results
            exclude_domains: List of domains to exclude from search results
            start_published_date: Only return content published after this date (ISO format)
            end_published_date: Only return content published before this date (ISO format)
            user_location: Two-letter country code for localized results

        Returns:
            JSON-encoded string containing search results
        """
        try:
            from exa_py import Exa
        except ImportError:
            raise ImportError("exa-py is not installed in the tool execution environment")

        if not query.strip():
            return json.dumps({"error": "Query cannot be empty", "query": query})

        # Get EXA API key from agent environment or tool settings
        agent_state_tool_env_vars = agent_state.get_agent_env_vars_as_dict()
        exa_api_key = agent_state_tool_env_vars.get("EXA_API_KEY") or tool_settings.exa_api_key
        if not exa_api_key:
            raise ValueError("EXA_API_KEY is not set in environment or on agent_state tool execution environment variables.")

        logger.info(f"[DEBUG] Starting Exa web search for query: '{query}' with {num_results} results")

        # Build search parameters
        search_params = {
            "query": query,
            "num_results": min(max(num_results, 1), 100),  # Clamp between 1-100
            "type": "auto",  # Always use auto search type
        }

        # Add optional parameters if provided
        if category:
            search_params["category"] = category
        if include_domains:
            search_params["include_domains"] = include_domains
        if exclude_domains:
            search_params["exclude_domains"] = exclude_domains
        if start_published_date:
            search_params["start_published_date"] = start_published_date
        if end_published_date:
            search_params["end_published_date"] = end_published_date
        if user_location:
            search_params["user_location"] = user_location

        # Configure contents retrieval
        contents_params = {
            "text": include_text,
            "highlights": {"num_sentences": 2, "highlights_per_url": 3, "query": query},
            "summary": {"query": f"Summarize the key information from this content related to: {query}"},
        }

        def _sync_exa_search():
            """Synchronous Exa API call to run in thread pool."""
            exa = Exa(api_key=exa_api_key)
            return exa.search_and_contents(**search_params, **contents_params)

        try:
            # Perform search with content retrieval in thread pool to avoid blocking event loop
            logger.info(f"[DEBUG] Making async Exa API call with params: {search_params}")
            result = await asyncio.to_thread(_sync_exa_search)

            # Format results
            formatted_results = []
            for res in result.results:
                formatted_result = {
                    "title": res.title,
                    "url": res.url,
                    "published_date": res.published_date,
                    "author": res.author,
                }

                # Add content if requested
                if include_text and hasattr(res, "text") and res.text:
                    formatted_result["text"] = res.text

                # Add highlights if available
                if hasattr(res, "highlights") and res.highlights:
                    formatted_result["highlights"] = res.highlights

                # Add summary if available
                if hasattr(res, "summary") and res.summary:
                    formatted_result["summary"] = res.summary

                formatted_results.append(formatted_result)

            response = {"query": query, "results": formatted_results}

            logger.info(f"[DEBUG] Exa search completed successfully with {len(formatted_results)} results")
            return json.dumps(response, indent=2, ensure_ascii=False)

        except Exception as e:
            logger.info(f"Exa search failed for query '{query}': {str(e)}")
            return json.dumps({"query": query, "error": f"Search failed: {str(e)}"})

    async def fetch_webpage(self, agent_state: "AgentState", url: str) -> str:
        """
        Fetch a webpage and convert it to markdown/text format using Exa API (if available) or trafilatura/readability.

         rewrite): the SSRF guard applies to LOCAL fetches
        only — Exa fetches from Exa's servers, not ours. Local fetches are
        pinned PER SESSION (a per-call adapter whose HTTPSConnection dials
        the pinned IP; SNI + cert checking keep the hostname — no global
        create_connection patching, no cross-request leakage). Redirects
        are re-validated + re-pinned per hop; the body is streamed with a
        hard 5MB cap. Every blocking call runs in asyncio.to_thread.
        """
        import asyncio
        from urllib.parse import urlparse

        import html2text
        import requests
        from readability import Document
        from trafilatura import extract

        # Validate URL scheme - only HTTP and HTTPS are supported
        parsed_url = urlparse(url)
        if parsed_url.scheme.lower() not in ("http", "https"):
            raise ValueError(
                f"Invalid URL scheme '{parsed_url.scheme}'. Only 'http' and 'https' URLs are supported. "
                f"Local file paths (file://) and other protocols cannot be fetched."
            )

        # ---- Exa first (fetches from Exa's servers; no SSRF guard) ----
        # the ORIGINAL call shape restored —
        # get_contents([url], text=True) and the json.dumps return with
        # title/url/text that agents received before .41.
        try:
            from exa_py import Exa

            agent_state_tool_env_vars = agent_state.get_agent_env_vars_as_dict()
            exa_api_key = agent_state_tool_env_vars.get("EXA_API_KEY") or tool_settings.exa_api_key
            if exa_api_key:
                exa = Exa(api_key=exa_api_key)
                results = await asyncio.to_thread(exa.get_contents, [url], text=True)
                if results and len(results.results) > 0:
                    result = results.results[0]
                    payload = {"title": getattr(result, "title", None), "url": getattr(result, "url", url), "text": result.text}
                    return json.dumps(payload, indent=2, ensure_ascii=False)
                logger.info("[DEBUG] Exa fetch returned no results; falling back to local fetch")
        except Exception as e:
            logger.info(f"Exa fetch failed for url '{url}': {str(e)}; falling back to local fetch")

        # ---- Local fetch path (SSRF-guarded, pinned, to_thread) ----
        from letta.helpers.url_validation import validate_mcp_server_url

        validate_mcp_server_url(url)

        _MAX_BODY = 5 * 1024 * 1024
        _MAX_HOPS = 5

        async def _guarded_fetch(target_url):
            def _blocking():
                session = requests.Session()
                current = target_url
                for _hop in range(_MAX_HOPS + 1):
                    validate_mcp_server_url(current)
                    pinned_ip = _resolve_pinned(current)
                    current_parsed = urlparse(current)

                    # the adapter comes from the module-level factory
                    # (testable — reverting 's signature fails the test)
                    from requests.adapters import HTTPAdapter

                    session.mount("https://", _make_pinned_adapter(pinned_ip, current_parsed.hostname, "https", HTTPAdapter))
                    session.mount("http://", _make_pinned_adapter(pinned_ip, current_parsed.hostname, "http", HTTPAdapter))

                    resp = session.get(
                        current,
                        timeout=30,
                        headers={"User-Agent": "Mozilla/5.0 (compatible; LettaBot/1.0)"},
                        allow_redirects=False,
                        stream=True,
                        verify=True,
                    )
                    if resp.is_redirect:
                        from urllib.parse import urljoin

                        current = urljoin(current, resp.headers.get("Location", ""))
                        np_ = urlparse(current)
                        if np_.scheme not in ("http", "https"):
                            raise ValueError(f"Redirect to non-http(s) scheme: {np_.scheme}")
                        continue
                    chunks = []
                    total = 0
                    for chunk in resp.iter_content(chunk_size=64 * 1024):
                        total += len(chunk)
                        if total > _MAX_BODY:
                            raise ValueError(f"Response body exceeds the {_MAX_BODY} byte cap")
                        chunks.append(chunk)
                    return resp, b"".join(chunks)
                raise ValueError("Too many redirects cap: 5)")

            return await asyncio.to_thread(_blocking)

        response, body_bytes = await _guarded_fetch(url)
        response.raise_for_status()
        html_content = body_bytes.decode(response.encoding or "utf-8", errors="replace")

        # trafilatura FIRST (on the guarded body — never
        # trafilatura's own fetch_url, which bypasses the guard), then
        # readability fallback.
        md = extract(html_content, output_format="markdown")
        if md:
            return md
        doc = Document(html_content)
        clean_html = doc.summary(html_partial=True)
        return html2text.html2text(clean_html)
