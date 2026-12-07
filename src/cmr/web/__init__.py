"""Web app for cmr diagnose: upload a cine MRI, follow the progress, read the report. Research use only."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("cmr.web.access")


def create_app(**kwargs: Any):
    """Builds the Flask app (see cmr.web.app.create_app)."""
    from cmr.web.app import create_app as _create

    return _create(**kwargs)


def serve(host: str = "127.0.0.1", port: int = 8786) -> None:
    """Serves the app in this process with one thread per request.

    The server does not fork. On macOS a forked worker cannot use Metal (MPS) reliably, and the pipeline uses MPS.
    The access log has the method, the path without the query string and the status. It has no client address.
    """
    from werkzeug.serving import WSGIRequestHandler, make_server

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")

    class _Handler(WSGIRequestHandler):
        def log_request(self, code: Any = "-", size: Any = "-") -> None:
            logger.info('"%s %s" %s', self.command, self.path.split("?", 1)[0], getattr(code, "value", code))

        def log(self, type: str, message: str, *args: Any) -> None:  # noqa: A002 - werkzeug signature
            if type == "error":
                logger.warning("request error: %s", message % args if args else message)

    app = create_app()
    server = make_server(host, port, app, threaded=True, request_handler=_Handler)
    logger.info("serving on http://%s:%s", host, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
