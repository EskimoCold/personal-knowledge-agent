import asyncio
import socket
from ipaddress import IPv6Address, IPv6Network, ip_address

import httpcore
import httpx

from app.processing.webpage.exceptions import PageError

GLOBAL_UNICAST = IPv6Network("2000::/3")


class PublicNetworkBackend(httpcore.AnyIOBackend):
    async def connect_tcp(
        self, host, port, timeout=None, local_address=None, socket_options=None
    ):
        loop = asyncio.get_running_loop()
        try:
            async with asyncio.timeout(timeout) as budget:
                records = await loop.getaddrinfo(
                    host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
                )
                addresses = list(
                    dict.fromkeys(_public_address(record[4][0]) for record in records)
                )
                if not addresses:
                    raise PageError("Could not resolve the webpage hostname.")

                deadline = budget.when()
                error = httpcore.ConnectError("Could not connect to the webpage.")
                for index, address in enumerate(addresses):
                    attempt_timeout = (
                        (deadline - loop.time()) / (len(addresses) - index)
                        if deadline is not None
                        else None
                    )
                    try:
                        return await super().connect_tcp(
                            address,
                            port,
                            timeout=attempt_timeout,
                            local_address=local_address,
                            socket_options=socket_options,
                        )
                    except httpcore.ConnectTimeout as exc:
                        error = exc
                    except httpcore.ConnectError:
                        pass
                raise error
        except socket.gaierror:
            raise PageError("Could not resolve the webpage hostname.") from None
        except TimeoutError:
            raise httpcore.ConnectTimeout("Webpage connection timed out.") from None


def _public_address(value: str) -> str:
    address = ip_address(value)
    if isinstance(address, IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if (
        not address.is_global
        or address.is_multicast
        or address.is_reserved
        or (
            isinstance(address, IPv6Address)
            and (address not in GLOBAL_UNICAST or address.scope_id or address.sixtofour)
        )
    ):
        raise PageError("Only public webpage addresses are allowed.")
    return str(address)


class ResponseStream(httpx.AsyncByteStream):
    def __init__(self, response: httpcore.Response):
        self.response = response

    async def __aiter__(self):
        async for part in self.response.aiter_stream():
            yield part

    async def aclose(self) -> None:
        await self.response.aclose()


class PublicPageTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.pool = httpcore.AsyncConnectionPool(
            ssl_context=httpx.create_ssl_context(trust_env=False),
            network_backend=PublicNetworkBackend(),
            keepalive_expiry=5.0,
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.pool.handle_async_request(
            httpcore.Request(
                method=request.method,
                url=httpcore.URL(
                    scheme=request.url.raw_scheme,
                    host=request.url.raw_host,
                    port=request.url.port,
                    target=request.url.raw_path,
                ),
                headers=request.headers.raw,
                content=request.stream,
                extensions=request.extensions,
            )
        )
        return httpx.Response(
            response.status,
            headers=response.headers,
            stream=ResponseStream(response),
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        await self.pool.aclose()
