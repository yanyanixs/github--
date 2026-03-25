"""
Modular RAG MCP Server - Main Entry Point

This is the entry point for the MCP Server. It initializes the configuration,
sets up logging, and starts the MCP server over stdio transport.
"""

import sys

from src.mcp_server.server import main as mcp_main


def main() -> int:
    """
    Main entry point for the MCP Server.
    
    Returns:
        int: Exit code (0 for success, non-zero for failure)
    """
    return mcp_main()


if __name__ == "__main__":
    sys.exit(main())
