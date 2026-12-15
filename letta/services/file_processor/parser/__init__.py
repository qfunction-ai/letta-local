"""One place chooses the file parser. Mistral is a cloud provider, so
the choice is gated by the provider posture like any other cloud call:
a configured Mistral key counts only when the posture allows Mistral;
otherwise the local Markitdown parser runs (and the posture refusal is
logged, so the operator knows why the configured parser is not used)."""

from letta.log import get_logger

logger = get_logger(__name__)


def build_file_parser(env=None):
    """Return the file parser for this server.

    Mistral's parser runs only when an API key is configured AND the
    provider posture allows mistral; every other case uses the local
    Markitdown parser. A posture refusal falls back to the local parser;
    any other error from the posture check propagates."""
    from letta.llm_api.provider_posture import ProviderDisabled
    from letta.settings import settings

    if not settings.mistral_api_key:
        from letta.services.file_processor.parser.markitdown_parser import MarkitdownFileParser

        return MarkitdownFileParser()

    from letta.llm_api.provider_posture import check_allowed

    try:
        check_allowed("mistral", env=env)
    except ProviderDisabled as e:
        logger.warning(
            "Mistral is configured but the provider posture disables it: %s; using the local parser.",
            e,
        )
        from letta.services.file_processor.parser.markitdown_parser import MarkitdownFileParser

        return MarkitdownFileParser()
    from letta.services.file_processor.parser.mistral_parser import MistralFileParser

    return MistralFileParser()
