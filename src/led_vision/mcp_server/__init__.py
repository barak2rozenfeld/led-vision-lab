"""Model Context Protocol server exposing the LED detectors as tools.

The tool logic lives in :mod:`led_vision.mcp_server.tools` (pure functions, no MCP
dependency) and is wrapped for stdio transport in :mod:`led_vision.mcp_server.server`.
"""
