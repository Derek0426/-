"""Exercise Uvicorn's HTTP/1.1 protocol without sockets on restricted Windows runners."""
import asyncio
import selectors
import threading

import h11
import httpx
import uvicorn
from uvicorn.protocols.http.h11_impl import H11Protocol
from uvicorn.server import ServerState


class EventSelector(selectors.SelectSelector):
    def __init__(self):
        super().__init__()
        self.wake=threading.Event()

    def select(self, timeout=None):
        self.wake.wait(timeout)
        self.wake.clear()
        return []


class MemoryLoop(asyncio.SelectorEventLoop):
    def __init__(self):
        super().__init__(EventSelector())

    def _make_self_pipe(self):
        pass

    def _write_to_self(self):
        self._selector.wake.set()

    def _close_self_pipe(self):
        pass


class Wire(asyncio.Transport):
    def __init__(self):
        super().__init__()
        self.buffer=bytearray()
        self.closed=asyncio.Event()

    def write(self,data):
        self.buffer.extend(data)

    def is_closing(self):
        return self.closed.is_set()

    def close(self):
        self.closed.set()


class HTTPProtocolTransport(httpx.BaseTransport):
    def __init__(self,app):
        self.config=uvicorn.Config(app,http="h11",log_level="error",access_log=False)
        self.config.load()

    async def exchange(self,request):
        server=H11Protocol(self.config,server_state=ServerState(),app_state={})
        wire=Wire()
        server.connection_made(wire)
        client=h11.Connection(h11.CLIENT)
        headers=[(k,v) for k,v in request.headers.raw if k.lower()!=b"connection"]
        headers.append((b"Connection",b"close"))
        data=client.send(h11.Request(method=request.method,target=request.url.raw_path,headers=headers))
        data+=client.send(h11.Data(data=request.read()))+client.send(h11.EndOfMessage())
        server.data_received(data)
        await asyncio.wait_for(wire.closed.wait(),60)
        client.receive_data(bytes(wire.buffer))
        response=client.next_event()
        body=bytearray()
        while True:
            event=client.next_event()
            if isinstance(event,h11.EndOfMessage):
                break
            assert isinstance(event,h11.Data)
            body.extend(event.data)
        server.connection_lost(None)
        return httpx.Response(response.status_code,headers=list(response.headers),content=bytes(body))

    def handle_request(self,request):
        with asyncio.Runner(loop_factory=MemoryLoop) as runner:
            return runner.run(self.exchange(request))
