"""Douyin provider modules: HTTP fast-path, stealth XHR browser, shared browser, and Web DM."""

from .browser_xhr import BrowserXhrTransport, detect_block_signal
from .dm_client import (
    DouyinDmClient,
    chunk_dm_text,
    clean_conversation_title,
    convert_image_for_douyin_dm,
    match_conversation_title,
    parse_share_panel_friend_name,
)
from .http_fast import HttpFastTransport
from .imapi_proto import (
    IMAPI_GET_BY_CONVERSATION_URL,
    build_get_by_conversation_request,
    decode_get_by_conversation_response,
    decrypt_dm_image_bytes,
    parse_conv_request_body,
    parse_dm_message,
    sniff_image_ext,
)
from .shared_browser import (
    DOUYIN_CHAT_URL,
    DOUYIN_HOME_URL,
    SharedBrowserManager,
    parse_cookies,
)

__all__ = [
    "BrowserXhrTransport",
    "DOUYIN_CHAT_URL",
    "DOUYIN_HOME_URL",
    "DouyinDmClient",
    "HttpFastTransport",
    "IMAPI_GET_BY_CONVERSATION_URL",
    "SharedBrowserManager",
    "build_get_by_conversation_request",
    "chunk_dm_text",
    "clean_conversation_title",
    "convert_image_for_douyin_dm",
    "decode_get_by_conversation_response",
    "decrypt_dm_image_bytes",
    "detect_block_signal",
    "match_conversation_title",
    "parse_conv_request_body",
    "parse_cookies",
    "parse_dm_message",
    "parse_share_panel_friend_name",
    "sniff_image_ext",
]
