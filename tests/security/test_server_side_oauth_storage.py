"""ServerSideOAuth must leave the OAuth context backed by the database token
storage: fastmcp 2.13's OAuth client creates an in-memory store in its
constructor (emitting a not-recommended-for-production warning), and Letta
replaces it with DatabaseTokenStorage right after super().__init__(). If that
swap is lost — or a fastmcp upgrade changes the lifecycle so the swap runs
too late — tokens would silently live in process memory (or a file store on
other versions) instead of the database. These tests pin the swap and the
lifecycle order."""

import inspect
from unittest.mock import MagicMock

from letta.services.mcp.oauth_utils import DatabaseTokenStorage
from letta.services.mcp.server_side_oauth import ServerSideOAuth

REDIRECT_URI = "http://localhost:8080/api/v1/ls/oauth/callback"


def _make_oauth():
    """A ServerSideOAuth with stubbed database collaborators and no network:
    super().__init__ only parses the URL, builds client metadata, and creates
    the storage context; nothing connects out."""
    manager = MagicMock()
    actor = MagicMock()
    actor.id = "user-00000000-0000-0000-0000-000000000000"
    return ServerSideOAuth(
        mcp_url="https://mcp.example.com/mcp",
        session_id="session-00000000-0000-0000-0000-000000000000",
        mcp_manager=manager,
        actor=actor,
        redirect_uri=REDIRECT_URI,
        scopes=None,
        exclude_resource_param=True,
    )


def test_the_stale_parent_storage_comment_is_gone():
    """2.13's parent creates an IN-MEMORY store (with a production warning),
    not a file store; the comment saying otherwise would mislead the next
    reader during exactly the upgrade this test guards against."""
    src = inspect.getsource(ServerSideOAuth)
    assert "FileTokenStorage" not in src, "the stale 'creates FileTokenStorage' comment is still there"


def test_context_storage_is_database_backed_after_init():
    """The swap ran: the context's storage is our DatabaseTokenStorage, not
    the MemoryStore-backed adapter fastmcp installed in the constructor."""
    oauth = _make_oauth()
    assert isinstance(oauth.context.storage, DatabaseTokenStorage)


def test_context_storage_is_not_the_constructor_adapter():
    """fastmcp's constructor builds token_storage_adapter (its own in-memory
    backend); the swap must have replaced the CONTEXT's storage reference —
    what mcp's OAuthClientProvider reads tokens through — with the database
    storage, not left it pointing through the adapter."""
    oauth = _make_oauth()
    assert hasattr(oauth, "token_storage_adapter"), "the constructor adapter attribute is missing"
    assert oauth.context.storage is not oauth.token_storage_adapter
    assert isinstance(oauth.context.storage, DatabaseTokenStorage)


def test_tokens_cannot_reach_a_memory_store_after_init():
    """Belt and braces: the context storage is our class, bound to OUR
    session — not a fastmcp MemoryStore and not the shared adapter."""
    oauth = _make_oauth()
    storage = oauth.context.storage
    # DatabaseTokenStorage is our class; anything else must fail this test
    assert type(storage).__name__ == "DatabaseTokenStorage"
    # and it must be the one bound to OUR session
    assert storage.session_id == "session-00000000-0000-0000-0000-000000000000"


