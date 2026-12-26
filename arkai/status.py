"""Status monitoring for all servers (inference, wtmcp, vectordb, GUI server)."""

import argparse

from arkai import inference as inference_module
from arkai import server as server_module
from arkai import utils
from arkai import vectordb as vectordb_module
from arkai import wtmcp as wtmcp_module


def exec_cmd(*_args) -> None:
    """Select 'status' command to execute."""
    cmd_status()


def ingest_cli_options(subparsers: argparse._SubParsersAction) -> None:
    """Create command subparser.

    Args:
        parser: The argparse subparser to add arguments to
    """
    subparsers.add_parser("status", help="Show status of all servers")


def cmd_status() -> None:
    """Show status of all servers (inference, wtmcp, vectordb, GUI server)."""
    utils.info("=== arkai Server Status ===\n")

    # Check inference server
    inference_running = inference_module.is_inference_running()
    if inference_running:
        pid = utils.read_pid(inference_module.get_inference_pid_path())
        try:
            state = utils.load_yaml(inference_module.get_inference_state_path())
        except Exception:
            state = None

        if not isinstance(state, dict) or state.get("backend") != "strata":
            state = inference_module.get_live_strata_state() or state

        if isinstance(state, dict) and state.get("backend") == "strata":
            profile = state.get("strata_profile", "unknown")
            ownership = "Arkai-owned" if state.get("strata_owned") else "reused"
            utils.info(f"✓ Inference: running (Strata profile {profile}; {ownership})")
        else:
            utils.info(f"✓ Inference: running (PID {pid})")

        if isinstance(state, dict):
            port = state.get("port", 8081)
            model = state.get("model", "unknown")
            utils.info(f"  Model: {model}")
            utils.info(f"  Port: {port}\n")
        else:
            utils.info("  (state file error)\n")
    else:
        utils.info("✗ Inference: stopped\n")

    # Check wtmcp server(s)
    running_ports = wtmcp_module._get_running_instances()
    if running_ports:
        utils.info(f"✓ wtmcp: running ({len(running_ports)} instance(s))")
        for port in running_ports:
            pid = utils.read_pid(wtmcp_module.get_wtmcp_pid_path(port))
            utils.info(f"  Port {port} (PID {pid})")
        utils.info("")
    else:
        utils.info("✗ wtmcp: stopped\n")

    # Check vectordb server
    vectordb_running = vectordb_module.is_vectordb_running()
    if vectordb_running:
        try:
            state = utils.load_yaml(vectordb_module.get_vectordb_state_path())
            port = state.get("port", 8082)
            vendor = state.get("vendor", "unknown")
            engine = state.get("engine", "unknown")
            databases = state.get("databases", [])
            utils.info(f"✓ Vectordb: running ({vendor} via {engine}, port {port})")
            if databases:
                utils.info(f"  Databases: {', '.join(databases)}\n")
            else:
                utils.info("  Databases: (none)\n")
        except Exception:
            utils.info("  (state file error)\n")
    else:
        utils.info("✗ Vectordb: stopped\n")

    # Check Arkai GUI server(s)
    running_ports = server_module._get_running_instances()
    if running_ports:
        for port in running_ports:
            utils.info(server_module.format_running(port))
        utils.info("")
    else:
        utils.info("✗ Server: stopped\n")
