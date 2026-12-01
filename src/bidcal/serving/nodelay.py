"""uvicorn h11 protocol that always sets TCP_NODELAY on accepted connections.

With `--workers > 1`, uvicorn hands the listening socket to child processes. asyncio only
sets TCP_NODELAY when `sock.proto == IPPROTO_TCP`; the inherited socket can report proto 0,
so Nagle stays on and the small second write of each response (h11 writes head and body
separately) waits for the client's delayed ACK (~40ms on Linux). Use with
`uvicorn ... --http bidcal.serving.nodelay:H11NoDelay`.
"""
import socket

from uvicorn.protocols.http.h11_impl import H11Protocol


class H11NoDelay(H11Protocol):
    def connection_made(self, transport):
        sock = transport.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        super().connection_made(transport)
