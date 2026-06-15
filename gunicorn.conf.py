"""Gunicorn configuration for production.

Loaded automatically when gunicorn is started with
  gunicorn -c gunicorn.conf.py app.main:app

Environment variables:
  GUNICORN_WORKERS   — number of worker processes   (default: 2)
  GUNICORN_THREADS   — threads per worker            (default: 1)
  GUNICORN_TIMEOUT   — worker silent timeout seconds (default: 120)
  SERVER_PORT        — TCP port to bind on           (default: 8000)
"""
import os

# --- Binding ---------------------------------------------------------------
bind = f"0.0.0.0:{os.getenv('SERVER_PORT', '8000')}"

# --- Worker processes -------------------------------------------------------
# For an async FastAPI app the recommended formula is:
#   workers = 2 * cpu_count + 1 (for CPU-bound)  or  1–2 (for I/O-bound async)
# We default to 2 so the container stays predictable; scale horizontally
# via replicas rather than per-pod worker count.
workers = int(os.getenv("GUNICORN_WORKERS", "1"))
worker_class = "uvicorn.workers.UvicornWorker"
threads = int(os.getenv("GUNICORN_THREADS", "1"))

# --- Timeouts --------------------------------------------------------------
timeout = int(os.getenv("GUNICORN_TIMEOUT", "120"))
keepalive = 5
graceful_timeout = 30

# --- Worker recycling -------------------------------------------------------
# Recycle workers after N requests to prevent memory leaks accumulating in
# long-running processes. Jitter prevents all workers recycling simultaneously.
max_requests        = int(os.getenv("GUNICORN_MAX_REQUESTS", "1000"))
max_requests_jitter = int(os.getenv("GUNICORN_MAX_REQUESTS_JITTER", "200"))

# --- Logging ---------------------------------------------------------------
# JSON-structured logs are handled by the app; gunicorn uses plain text here
# so the structured log exporter (Phase 6) can decorate at the app layer.
accesslog = "-"   # stdout
errorlog  = "-"   # stderr
loglevel  = os.getenv("LOG_LEVEL", "info")
access_log_format = '%(h)s %(l)s %(u)s %(t)s "%(r)s" %(s)s %(b)s %(D)sµs'

# --- Process naming --------------------------------------------------------
proc_name = "opsagent-python-agent"

# --- Worker temp dir -------------------------------------------------------
# Default is /home/<user> which may not exist for non-root container users.
# /tmp is always writable and safe for ephemeral worker heartbeat files.
worker_tmp_dir = "/tmp"

# --- Security --------------------------------------------------------------
# Limit request line and headers to avoid header injection attacks.
limit_request_line        = 8190
limit_request_fields      = 100
limit_request_field_size  = 8190

# --- Preload ---------------------------------------------------------------
# Load the application before forking workers. Saves memory (copy-on-write)
# but means startup I/O (DB connections, embedding model) runs once in the
# master process. Disable if workers need isolated state.
preload_app = False
