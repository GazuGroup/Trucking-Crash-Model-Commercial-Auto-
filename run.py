"""Start the Trucking Crash Risk portal with waitress.

    python run.py                 # serves on PORTAL_HOST:PORTAL_PORT (default 127.0.0.1:8080)
"""

from waitress import serve

from app import create_app
from app.services import load_services

app = create_app()

if __name__ == "__main__":
    load_services(app)
    host, port = app.config["HOST"], app.config["PORT"]
    print(f"Trucking Crash Risk portal on http://{host}:{port}")
    serve(app, host=host, port=port, threads=8)
