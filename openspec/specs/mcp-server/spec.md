# mcp-server Specification

## Purpose
Define el módulo **Model Context Protocol (MCP)** integrado en `basic_image_editor` (`src/mcp_server.py` + `src/ui/gui_mcp.py`) para permitir que clientes de IA externos (Claude Desktop, Cursor, Gemini CLI, Antigravity) controlen tanto sesiones *headless* como la GUI PyQt6 activa accediendo a todos los parámetros, presets, geometría, historial, versiones y exportación nativa de 24 MP+.

## Requirements
### Requirement: Dual MCP Transport Without External Dependencies
The MCP module MUST operate using Python standard library JSON-RPC 2.0 without requiring third-party MCP server dependencies, supporting:
- Headless `stdio` (`./reveal.sh mcp` / `main.py mcp`)
- Local Streamable HTTP (`POST /mcp`) and SSE (`GET /sse` + `POST /messages`) bound strictly to `127.0.0.1`
- Optional `stdio` proxy (`main.py mcp --connect http://127.0.0.1:8765/mcp`) bridging into a live GUI session.

#### Scenario: Headless stdio initialization and tool discovery
- **WHEN** an external AI client sends `initialize` and `tools/list` over `stdin`
- **THEN** the server responds with `serverInfo.name = "basic-image-editor-mcp"` and all 14 editing tools.

### Requirement: Full Parameter, Preset, Geometry, Version, Preview, and Export Access
The MCP server MUST expose tools (`get_photo_state`, `get_photo_preview`, `open_photo`, `list_presets`, `apply_preset`, `set_parameters`, `auto_develop`, `apply_geometry`, `history_action`, `manage_versions`, `save_custom_preset`, `export_photo`, `list_export_formats`, `list_folder_photos`), resources (`bie://photo/state`, `bie://presets/catalog`, `bie://formats/catalog`), and prompts (`develop_photo`).

#### Scenario: External AI adjusts all 14 parameters and receives visual preview
- **WHEN** an external AI calls `set_parameters` with RAW and classic adjustments followed by `get_photo_preview`
- **THEN** all parameters are clamped and applied, history is updated, and a base64 JPEG `image` content block is returned.

### Requirement: Live GUI Activation and Thread-Safe Synchronization
The desktop GUI MUST allow activating/deactivating the local MCP server from the `IA` menu (`🌐 Activar Servidor MCP` / `⚙️ Configurar MCP (IA Externa)...`) or via `--mcp [--mcp-port PORT]`, marshalling all MCP calls safely onto the Qt main thread and refreshing canvas, sliders, history, and versions live.

#### Scenario: GUI MCP bridge updates active tab sliders and exports
- **WHEN** MCP is enabled in `ImageEditorApp` and an external client calls `apply_preset`, `set_parameters`, and `export_photo` over HTTP
- **THEN** the active `EditorTab` updates live on the Qt main thread and exports the image at native resolution.
