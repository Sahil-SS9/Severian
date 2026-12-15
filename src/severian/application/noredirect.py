"""Open a request without ever following a redirect.

For a call that carries an API key. The default urllib opener follows a redirect and copies the request's headers to
the new target, ``Authorization`` included, so a misconfigured or hostile endpoint could answer ``302`` with a
``Location`` on another origin and collect the key. This opener refuses instead: any ``301``, ``302``, ``303``,
``307`` or ``308`` ends the call with an :class:`urllib.error.HTTPError` carrying the redirect's own status, which each
caller already handles as an error answer. Nothing is sent anywhere else, so neither the key nor the payload moves.

The refusal fires before urllib reads the ``Location`` header: the target is never parsed, followed, logged or put in
the error, so a server cannot shape the message. The opener is built for each call and installed nowhere, so the rule
holds for these callers only and every other use of urllib in the process behaves as before. Building one costs about
5 ms against a model call that takes seconds, and it means the certificate store is read afresh, as ``urlopen`` does
only on its first use.

A caller keeps its ``opener`` argument: tests and embedders pass their own callable, and this function is only the
default behind it.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from typing import Any

REFUSED = "redirect refused (not followed)"


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Answer every redirect status the standard handler follows with the redirect itself, as an error."""

    def http_error_302(self, req: Any, fp: Any, code: int, msg: str, headers: Any) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, REFUSED, headers, fp)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def open_without_redirects(request: urllib.request.Request, timeout: float) -> Any:
    """``urlopen(request, timeout=timeout)`` that raises ``HTTPError`` on a redirect instead of following it."""
    return urllib.request.build_opener(_RefuseRedirects()).open(request, timeout=timeout)
