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
from letta.services.tool_executor.tool_executor_base import ToolExecutor
from letta.settings import tool_settings

logger = get_logger(__name__)


class LettaBuiltinToolExecutor(ToolExecutor):
    """Executor for built in Letta tools."""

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

        return ToolExecutionResult(
            status="success",
            func_return=function_response,
            agent_state=agent_state,
        )

    async def run_code_with_tools(self, agent_state: "AgentState", code: str) -> ToolExecutionResult:
        from e2b_code_interpreter import AsyncSandbox

        from letta.utils import get_friendly_error_msg

        if tool_settings.e2b_api_key is None:
            raise ValueError("E2B_API_KEY is not set")

        env = {"LETTA_AGENT_ID": agent_state.id}
        env.update(agent_state.get_agent_env_vars_as_dict())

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
        from letta.schemas.enums import ToolType

        if agent_state and agent_state.tools:
            for tool in agent_state.tools:
                if tool.tool_type == ToolType.CUSTOM and tool.source_code:
                    # simply append the source code of the tool
                    # TODO: can get rid of this option
                    tool_source_code += tool.source_code + "\n\n"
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
                    tool_source_code += "\n".join(tool_lines) + "\n\n"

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

    async def run_code(self, agent_state: "AgentState", code: str, language: Literal["python", "js", "ts", "r", "java"]) -> str:
        from e2b_code_interpreter import AsyncSandbox

        if tool_settings.e2b_api_key is None:
            raise ValueError("E2B_API_KEY is not set")

        # Create the sandbox, using template if configured (similar to tool_execution_sandbox.py)
        if tool_settings.e2b_sandbox_template_id:
            sbx = await AsyncSandbox.create(tool_settings.e2b_sandbox_template_id, api_key=tool_settings.e2b_api_key)
        else:
            sbx = await AsyncSandbox.create(api_key=tool_settings.e2b_api_key)

        # Inject source code from agent's tools to enable programmatic tool calling
        # This allows Claude to compose tools in a single code execution, e.g.:
        #   run_code_with_tools("result = add(multiply(4, 5), 6)")
        if language == "python" and agent_state and agent_state.tools:
            tool_source_code = ""
            for tool in agent_state.tools:
                if tool.source_code:
                    tool_source_code += tool.source_code + "\n\n"
            if tool_source_code:
                code = tool_source_code + code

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

        S-4 (I54-1/I54-2 rewrite): the SSRF guard applies to LOCAL fetches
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
        from trafilatura import extract, fetch_url

        # Validate URL scheme - only HTTP and HTTPS are supported
        parsed_url = urlparse(url)
        if parsed_url.scheme.lower() not in ("http", "https"):
            raise ValueError(
                f"Invalid URL scheme '{parsed_url.scheme}'. Only 'http' and 'https' URLs are supported. "
                f"Local file paths (file://) and other protocols cannot be fetched."
            )

        # ---- Exa first (fetches from Exa's servers; no SSRF guard) ----
        # I55-2 item 2: the ORIGINAL call shape restored —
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

        import ipaddress
        import socket

        def _resolve_pinned(target_url):
            p = urlparse(target_url)
            host = p.hostname
            port = p.port or (443 if p.scheme == "https" else 80)
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            ips = {ai[4][0] for ai in infos}
            public = sorted(ipaddress.ip_address(ip) for ip in ips if ipaddress.ip_address(ip).is_global)
            if not public:
                raise ValueError(f"URL resolves to no public IP: {host}")
            return str(public[0])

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

                    # I55-1: the adapter overrides get_connection_with_tls_context
                    # (requests 2.32.x path) AND get_connection (older). The
                    # HTTPS pool dials the pinned IP with server_hostname/
                    # assert_hostname = the hostname; the HTTP pool gets a
                    # pinned plain connection (no TLS). Per-session, no
                    # global state.
                    from requests.adapters import HTTPAdapter
                    from urllib3.connection import HTTPSConnection, HTTPConnection

                    def _make_adapter(for_scheme):
                        class _HTTPSConn(HTTPSConnection):
                            _pinned = pinned_ip
                            _orig_host = current_parsed.hostname

                            def _new_conn(self2):
                                self2._dns_host = self2._pinned
                                self2.server_hostname = self2._orig_host
                                conn = HTTPSConnection._new_conn(self2)
                                if hasattr(conn, "post_context"):
                                    pass
                                return conn

                        class _HTTPConn(HTTPConnection):
                            _pinned = pinned_ip

                            def _new_conn(self2):
                                self2._dns_host = self2._pinned
                                return HTTPConnection._new_conn(self2)

                        cls = _HTTPSConn if for_scheme == "https" else _HTTPConn

                        class _Adapter(HTTPAdapter):
                            # I58-2: the REAL signatures — requests 2.32 calls
                            # get_connection_with_tls_context(request, verify,
                            # proxies, cert); dropping any of them broke verify
                            # and proxy support.
                            def get_connection_with_tls_context(self, request, verify, proxies=None, cert=None):
                                pool = super().get_connection_with_tls_context(request, verify, proxies=proxies, cert=cert)
                                pool.ConnectionCls = cls
                                return pool

                            # I59-1: HTTPAdapter.get_connection takes only
                            # (url, proxies) — no cert kwarg ever existed here.
                            def get_connection(self, url, proxies=None):
                                pool = super().get_connection(url, proxies=proxies)
                                pool.ConnectionCls = cls
                                return pool

                        return _Adapter()

                    session.mount("https://", _make_adapter("https"))
                    session.mount("http://", _make_adapter("http"))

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
                            raise ValueError(f"Response body exceeds the {_MAX_BODY} byte cap (S-4)")
                        chunks.append(chunk)
                    return resp, b"".join(chunks)
                raise ValueError("Too many redirects (S-4 cap: 5)")

            return await asyncio.to_thread(_blocking)

        response, body_bytes = await _guarded_fetch(url)
        response.raise_for_status()
        html_content = body_bytes.decode(response.encoding or "utf-8", errors="replace")

        # I55-2 item 1: trafilatura FIRST (on the guarded body — never
        # trafilatura's own fetch_url, which bypasses the guard), then
        # readability fallback.
        md = extract(html_content, output_format="markdown")
        if md:
            return md
        doc = Document(html_content)
        clean_html = doc.summary(html_partial=True)
        return html2text.html2text(clean_html)
