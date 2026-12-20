"""Start the local Flask dashboard."""

import argparse

from ids.web import create_app


def main():
    parser = argparse.ArgumentParser(description="Run the local Team 18 dashboard.")
    # The web server port is independent of the destination ports in the flow data.
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    try:
        # Load the saved model when the app starts.
        app = create_app()
    except ValueError as error:
        parser.error(str(error))
    # Bind to the loopback interface for the local demo.
    print(f"Team 18 dashboard: open http://127.0.0.1:{args.port} (press Ctrl+C to stop)")
    # Disabling the reloader keeps the same model in memory throughout the demo.
    app.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
