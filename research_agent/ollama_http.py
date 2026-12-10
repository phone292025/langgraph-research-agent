"""HTTP to the Ollama server through one shared connection pool.

On Windows, "localhost" resolves to the IPv6 address ::1 first. Ollama listens on
127.0.0.1 by default, so each new connection to localhost waits about 2 seconds before
it falls back to IPv4. A turn makes 10 to 15 calls to Ollama, which once added about
25 seconds to a 36-second answer. The default address is now 127.0.0.1, and this
shared session keeps connections open, so with any address only a new connection
pays the setup cost.

The researcher embeds queries and the citation check judges sentences from several
threads at once. requests' connection pool is thread-safe, and the default pool keeps up
to 10 connections per host, more than those threads use.
"""

from __future__ import annotations

from http.cookiejar import DefaultCookiePolicy

import requests

SESSION = requests.Session()
# Ollama sets no cookies. Refuse any, so nothing one server sends reaches another.
SESSION.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
