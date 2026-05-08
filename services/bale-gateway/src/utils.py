import re
import logging
from typing import Optional

log = logging.getLogger(__name__)

BALE_MAX_CHARS = 4096


def escape_markdown_v2(text: str) -> str:
    """
    Bale MarkdownV2 requires escaping: . ! - ( ) [ ] { } # + = | > ~
    """
    special_chars = r'[\_\*\[\]\(\)\~\`\>\#\+\-\=\|\{\}\.\\!]'
    return re.sub(special_chars, lambda m: f'\\{m.group()}', text)


def truncate_for_bale(text: str, max_chars: int = BALE_MAX_CHARS) -> str:
    """Truncate message if over Bale's character limit."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars - 100] + "\n\n_(Message truncated. Contact support for full details.)_"
