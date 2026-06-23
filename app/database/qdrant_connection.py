import socket
import urllib.parse

from app.config.settings import QDRANT_URL


def _extract_host_port(url: str):
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname
    port = parsed.port

    if not host:
        return None, None

    if port:
        return host, port

    # Choose sensible defaults based on URL scheme. Cloud Qdrant endpoints use HTTPS (443).
    scheme = (parsed.scheme or "").lower()
    if scheme == "https":
        return host, 443
    if scheme == "http":
        return host, 80

    # Fallback to Qdrant default port when scheme is absent (e.g., host:port or bare host)
    return host, 6333


def qdrant_is_reachable(timeout_seconds: float = 1.0) -> bool:
    """Best-effort connectivity check for the configured Qdrant URL.

    This does NOT guarantee Qdrant is healthy, only that the TCP port accepts connections.
    """
    if not QDRANT_URL or not QDRANT_URL.strip():
        return False

    host, port = _extract_host_port(QDRANT_URL.strip())
    if not host or not port:
        return False

    try:
        with socket.create_connection((host, port), timeout=timeout_seconds):
            return True
    except Exception:
        return False

