#!/usr/bin/env python3
"""
Basic Image Editor - Command-Line Interface (v3.0 Native 24MP Float32 Batch Developer)
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Allows full headless batch RAW/photo development, session planning (JSON recipes),
auto-straightening, 1:1 Instagram exports, contact sheets, and sub-pixel SIFT
re-development of existing curated crops directly from the terminal without GUI.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

from src.processing.batch_developer import (
    develop_session,
    generate_session_recipe,
    redevelop_crops_from_raw,
    resolve_photo_files,
)
from src.processing.preset_engine import (
    PRESET_CATEGORY_ICONS,
    PRESET_DEFINITIONS,
    get_preset_variants,
    get_presets_by_category,
)

CLI_SUBCOMMANDS = ("presets", "reveal", "plan", "redevelop-crops")


def _parse_float_tuple(raw: str | None, expected_len: int, flag_name: str) -> tuple[float, ...] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != expected_len:
        raise argparse.ArgumentTypeError(
            f"{flag_name} expects {expected_len} comma-separated numbers, got: '{raw}'"
        )
    try:
        return tuple(float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid numeric values for {flag_name}: '{raw}'") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="basic-image-editor",
        description=(
            "Basic Image Editor — Revelador RAW 16-bit nativo 24MP float32 (GUI y CLI).\n"
            "Ejecuta sin argumentos para abrir la interfaz gráfica, o usa un subcomando CLI."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", title="Subcomandos CLI")

    # ------------------------------------------------------------------
    # 1. presets
    # ------------------------------------------------------------------
    p_presets = subparsers.add_parser(
        "presets",
        help="Lista todos los presets y subvariantes fotográficos disponibles (curados y personalizados).",
    )
    p_presets.add_argument(
        "--variants",
        action="store_true",
        help="Mostrar todas las subvariantes individuales (144+ presets).",
    )

    # ------------------------------------------------------------------
    # 2. reveal
    # ------------------------------------------------------------------
    p_rev = subparsers.add_parser(
        "reveal",
        help="Revela fotos o sesiones RAW 16-bit a resolución nativa 24MP float32.",
        description=(
            "Ejemplos:\n"
            "  ./reveal.sh reveal ../sesiones/2026-12-04_mercados --ids 5745 5746 5769 --session-layout\n"
            "  ./reveal.sh reveal foto.ARW --presets moderna_definida_hd kodachrome_64 --insta-1x1\n"
            "  ./reveal.sh reveal --recipe sesion_plan.json --session-layout --workers 3"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_rev.add_argument(
        "inputs",
        nargs="*",
        help="Archivos, carpetas o patrones glob (opcional si --recipe indica source_dir).",
    )
    p_rev.add_argument(
        "-o",
        "--output",
        default=None,
        help="Carpeta de salida (por defecto <origen>/seleccion_mejores con --session-layout o <origen>/reveladas_cli).",
    )
    p_rev.add_argument(
        "--ids",
        nargs="+",
        default=None,
        help="Filtrar por número o nombre de foto (ej: --ids 5745 5746 5769 o DSC05745,DSC05769).",
    )
    p_rev.add_argument(
        "--recipe",
        default=None,
        help="Archivo JSON con receta de sesión (ángulos, recortes, presets y parámetros por foto).",
    )
    p_rev.add_argument(
        "--presets",
        nargs="+",
        default=None,
        help="Presets a aplicar: IDs específicos, 'auto' (según escena), 'all' o 'none'.",
    )
    p_rev.add_argument(
        "--intensity",
        type=float,
        default=1.0,
        help="Intensidad de mezcla del preset de 0.0 a 1.0 (default: 1.0).",
    )
    p_rev.add_argument(
        "--insta-preset",
        default="auto",
        help="Preset para la versión cuadrada 1:1 de Instagram (default: auto).",
    )
    p_rev.add_argument(
        "--session-layout",
        action="store_true",
        help="Genera estructura completa de sesión (00_tal_cual_todas, 00_formato_1x1_instagram, 00_hojas_de_contacto, 00_RAW_originales_seleccionadas y subcarpetas por foto).",
    )
    p_rev.add_argument(
        "--flat",
        action="store_true",
        help="Guardar todas las versiones en la carpeta raíz de salida sin subcarpetas por foto.",
    )
    p_rev.add_argument("--tal-cual", dest="include_tal_cual", action="store_true", default=None, help="Guardar versión limpia 'tal cual' (sin preset artístico).")
    p_rev.add_argument("--no-tal-cual", dest="include_tal_cual", action="store_false", help="No generar versión 'tal cual'.")
    p_rev.add_argument("--insta-1x1", dest="include_insta_1x1", action="store_true", default=None, help="Generar versión cuadrada 1:1 para Instagram.")
    p_rev.add_argument("--no-insta-1x1", dest="include_insta_1x1", action="store_false", help="No generar versión 1:1.")
    p_rev.add_argument("--contact-sheet", dest="include_contact_sheet", action="store_true", default=None, help="Generar hoja de contacto comparativa por foto.")
    p_rev.add_argument("--no-contact-sheet", dest="include_contact_sheet", action="store_false", help="No generar hoja de contacto.")
    p_rev.add_argument("--copy-raws", dest="copy_raws", action="store_true", default=None, help="Copiar los RAW originales seleccionados a 00_RAW_originales_seleccionadas/.")
    p_rev.add_argument("--no-copy-raws", dest="copy_raws", action="store_false", help="No copiar los RAW originales.")

    p_rev.add_argument("--angle", type=float, default=None, help="Ángulo de enderezado en grados (+ antihorario, - horario).")
    p_rev.add_argument("--auto-straighten", action="store_true", help="Detectar y enderezar automáticamente horizontes/verticales.")
    p_rev.add_argument("--crop", default=None, help="Recorte normalizado 'x1,y1,x2,y2' en [0..1] (ej: 0.05,0.05,0.95,0.95).")
    p_rev.add_argument("--sq-spec", default=None, help="Encuadre 1:1 manual 'cx,cy,side' en [0..1] (ej: 0.50,0.48,0.90).")

    p_rev.add_argument("--no-auto-develop", action="store_true", help="Desactivar el ajuste automático base (EV/sombras/luces/WB/denoise).")
    p_rev.add_argument("--ev", type=float, default=None, help="Forzar Exposición EV (-1.5 a 1.5).")
    p_rev.add_argument("--shadows", type=float, default=None, help="Forzar Sombras (-1.0 a 1.0).")
    p_rev.add_argument("--highlights", type=float, default=None, help="Forzar Altas Luces (-1.0 a 1.0).")
    p_rev.add_argument("--wb-temp", type=float, default=None, help="Forzar Temperatura WB (-1.0 frío a 1.0 cálido).")
    p_rev.add_argument("--wb-tint", type=float, default=None, help="Forzar Matiz WB (-1.0 a 1.0).")
    p_rev.add_argument("--denoise", type=float, default=None, help="Forzar Reducción de Ruido (0.0 a 1.0).")
    p_rev.add_argument("--sharpen", type=float, default=None, help="Forzar Nitidez HD (0.0 a 1.0).")

    p_rev.add_argument(
        "--format",
        dest="output_format",
        default="jpeg",
        help="Formato de salida: jpg, png, png16, webp, webp_lossless, avif, tiff, tiff16, jp2, pdf, bmp, tga, qoi, gif, ico (default: jpg).",
    )
    p_rev.add_argument("--quality", type=int, default=96, help="Calidad para formatos con compresión (JPEG/WebP/AVIF/JP2/PDF, default: 96).")
    p_rev.add_argument("--workers", type=int, default=3, help="Procesos en paralelo (default: 3, recomendado <= 3 para 24MP).")
    p_rev.add_argument("--skip-existing", action="store_true", help="No sobrescribir JPGs que ya existan en destino.")
    p_rev.add_argument("--dry-run", action="store_true", help="Listar las fotos que se revelarían sin escribir archivos.")

    # ------------------------------------------------------------------
    # 3. plan
    # ------------------------------------------------------------------
    p_plan = subparsers.add_parser(
        "plan",
        help="Analiza una sesión y genera una receta JSON editable (ISO, escena, ángulos, presets y parámetros).",
    )
    p_plan.add_argument("inputs", nargs="+", help="Archivos, carpetas o patrones glob a analizar.")
    p_plan.add_argument("--ids", nargs="+", default=None, help="Filtrar por número o nombre de foto.")
    p_plan.add_argument("-o", "--output", default="session_recipe.json", help="Archivo JSON de salida (default: session_recipe.json).")
    p_plan.add_argument("--no-auto-straighten", action="store_true", help="No estimar ángulo de horizonte en la receta.")
    p_plan.add_argument("--max-presets", type=int, default=4, help="Número de presets sugeridos por foto (default: 4).")

    # ------------------------------------------------------------------
    # 4. redevelop-crops
    # ------------------------------------------------------------------
    p_rec = subparsers.add_parser(
        "redevelop-crops",
        help="Recupera encuadres y rotaciones exactos (SIFT + NCC) de JPGs existentes y los re-revela desde RAW a 24MP float32.",
    )
    p_rec.add_argument("targets", nargs="+", help="Carpetas o archivos JPG existentes a re-revelar en su sitio.")
    p_rec.add_argument("--raw-dir", required=True, help="Carpeta donde residen los archivos RAW (.ARW, etc.) originales.")
    p_rec.add_argument("--preset", default=None, help="Preset por defecto si no se deduce del nombre del archivo.")
    p_rec.add_argument("--min-ncc", type=float, default=0.78, help="Umbral mínimo de correlación NCC para aceptar alineación (default: 0.78).")
    p_rec.add_argument("--quality", type=int, default=96, help="Calidad JPEG 4:4:4 (default: 96).")
    p_rec.add_argument("--workers", type=int, default=2, help="Procesos en paralelo (default: 2).")
    p_rec.add_argument("--dry-run", action="store_true", help="Verificar alineación SIFT y presets sin sobrescribir archivos.")

    # ------------------------------------------------------------------
    # 5. mcp
    # ------------------------------------------------------------------
    p_mcp = subparsers.add_parser(
        "mcp",
        help="Inicia el servidor MCP (Model Context Protocol) para controlar el editor desde una IA externa.",
    )
    p_mcp.add_argument("--photo", default=None, help="Fotografía RAW o estándar inicial a cargar.")
    p_mcp.add_argument("--http", action="store_true", help="Ejecutar en modo HTTP/SSE local en lugar de stdio.")
    p_mcp.add_argument("--port", type=int, default=8765, help="Puerto HTTP local en modo --http (default: 8765).")
    p_mcp.add_argument(
        "--connect",
        default=None,
        help="Conecta stdio directamente a una GUI con MCP activo (p. ej. http://127.0.0.1:8765/mcp).",
    )

    return parser


def _cmd_presets(show_variants: bool = False) -> int:
    grouped = get_presets_by_category(include_base=True, include_variants=show_variants)
    total_all = sum(1 for pid in PRESET_DEFINITIONS if pid != "none")
    master_count = sum(1 for pid, m in PRESET_DEFINITIONS.items() if pid != "none" and not m.get("is_variant"))
    print(
        f"\n=== Filtros y Presets Fotográficos Disponibles ({master_count} familias · {total_all} con subvariantes · v3.1 16-bit Float32) ==="
    )
    for cat, items in grouped.items():
        if not items:
            continue
        icon = PRESET_CATEGORY_ICONS.get(cat, "•")
        print(f"\n  [{icon} {cat}] ({len(items)})")
        for meta in items:
            pid = meta["id"]
            badge = meta.get("badge", "")
            prefix = "      ↳ " if meta.get("is_variant") else "    - "
            print(f"{prefix}{pid:34s} | {meta['name']}  ({badge})")
            if not show_variants and pid != "none":
                variants = [v["id"] for v in get_preset_variants(pid) if v.get("is_variant")]
                if variants:
                    print(f"        Subvariantes: {', '.join(variants)}")
            else:
                print(f"        {meta['description']}")
    if not show_variants:
        print("\nUsa `./reveal.sh presets --variants` para ver el listado completo con descripciones.")
    print("Atajos admitidos en --presets: auto, all, none")
    return 0


def _cmd_reveal(args: argparse.Namespace) -> int:
    crop_box = _parse_float_tuple(args.crop, 4, "--crop")
    sq_spec = _parse_float_tuple(args.sq_spec, 3, "--sq-spec")

    # Resolve default output directory intelligently
    out_dir = args.output
    if not out_dir:
        base_dir = None
        if args.inputs:
            first = os.path.abspath(os.path.expanduser(args.inputs[0]))
            base_dir = first if os.path.isdir(first) else os.path.dirname(first)
        elif args.recipe:
            base_dir = os.path.dirname(os.path.abspath(os.path.expanduser(args.recipe)))
        base_dir = base_dir or os.getcwd()
        out_dir = os.path.join(base_dir, "seleccion_mejores" if args.session_layout else "reveladas_cli")

    dev_overrides = {
        "ev": args.ev,
        "shadows": args.shadows,
        "highlights": args.highlights,
        "wb_temp": args.wb_temp,
        "wb_tint": args.wb_tint,
        "denoise": args.denoise,
        "sharpen": args.sharpen,
    }

    def _on_progress(idx: int, total: int, res: dict):
        print(f"[{idx:02d}/{total:02d}] {res['message']}", flush=True)

    results = develop_session(
        inputs=args.inputs,
        out_dir=out_dir,
        ids=args.ids,
        recipe_path=args.recipe,
        presets=args.presets,
        preset_intensity=args.intensity,
        insta_preset=args.insta_preset,
        angle=args.angle,
        auto_straighten=args.auto_straighten,
        crop=crop_box,
        sq_spec=sq_spec,
        auto_develop=not args.no_auto_develop,
        dev_overrides=dev_overrides,
        session_layout=args.session_layout,
        flat=args.flat,
        include_tal_cual=args.include_tal_cual,
        include_insta_1x1=args.include_insta_1x1,
        include_contact_sheet=args.include_contact_sheet,
        copy_raws=args.copy_raws,
        quality=args.quality,
        output_format=args.output_format,
        workers=args.workers,
        force=not args.skip_existing,
        dry_run=args.dry_run,
        progress_callback=_on_progress,
    )

    if not results:
        print("No se encontraron fotos coincidentes para revelar.", file=sys.stderr)
        return 1

    ok_cnt = sum(1 for r in results if r["status"] in ("OK", "DRY_OK"))
    err_cnt = sum(1 for r in results if r["status"] == "ERROR")
    out_cnt = sum(len(r.get("saved", [])) for r in results)
    fmt_lbl = str(args.output_format or "jpg").upper()
    print(f"\nCompletado: {ok_cnt}/{len(results)} fotos ({out_cnt} archivos {fmt_lbl}) -> {os.path.abspath(out_dir)}")
    if err_cnt:
        print(f"Errores: {err_cnt}", file=sys.stderr)
        return 2
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    files = resolve_photo_files(args.inputs, ids=args.ids)
    if not files:
        print("No se encontraron fotos para analizar.", file=sys.stderr)
        return 1
    print(f"Analizando {len(files)} fotos para generar receta en {args.output}...", flush=True)
    recipe = generate_session_recipe(
        args.inputs,
        ids=args.ids,
        out_path=args.output,
        auto_straighten=not args.no_auto_straighten,
        max_presets=args.max_presets,
    )
    for stem, info in recipe["photos"].items():
        print(
            f"  {stem}: ISO {info['iso']} | {info['scene_type']} | ang={info['angle']:+.2f}° | "
            f"EV={info['ev']:+.2f} sh={info['shadows']:+.2f} dn={info['denoise']:.2f} | "
            f"presets={', '.join(info['presets'])}"
        )
    print(f"\nReceta guardada en: {os.path.abspath(args.output)}")
    print(f"Ejecuta ahora: ./reveal.sh reveal --recipe {args.output} --session-layout")
    return 0


def _cmd_redevelop_crops(args: argparse.Namespace) -> int:
    def _on_progress(idx: int, total: int, res: dict):
        print(f"[{idx:02d}/{total:02d}] {res['message']}", flush=True)

    results = redevelop_crops_from_raw(
        crop_dirs_or_files=args.targets,
        raw_dir=args.raw_dir,
        fallback_preset=args.preset,
        quality=args.quality,
        min_ncc=args.min_ncc,
        workers=args.workers,
        dry_run=args.dry_run,
        progress_callback=_on_progress,
    )
    if not results:
        print("No se encontraron archivos JPG para procesar.", file=sys.stderr)
        return 1

    errors = [r for r in results if r["status"] not in ("OK", "DRY_OK")]
    for e in errors:
        print(f"  [WARN] {e['message']}", file=sys.stderr)
    ok_n = len(results) - len(errors)
    print(f"\nResultado redevelop-crops: {ok_n}/{len(results)} grupos OK (dry_run={args.dry_run}).")
    return 2 if errors else 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from src.mcp_server import (
        DEFAULT_MCP_HOST,
        HeadlessPhotoController,
        LocalMCPHttpServer,
        proxy_stdio_to_http,
        serve_stdio,
    )

    connect_url = getattr(args, "connect", None)
    if connect_url:
        return proxy_stdio_to_http(connect_url)

    controller = HeadlessPhotoController(initial_photo=getattr(args, "photo", None))
    if getattr(args, "http", False):
        import time

        port = int(getattr(args, "port", 8765))
        server = LocalMCPHttpServer(controller, host=DEFAULT_MCP_HOST, port=port)
        server.start()
        print(
            f"MCP HTTP/SSE activo en {server.endpoint_url} (SSE: {server.sse_url}) — Ctrl+C para detener",
            file=sys.stderr,
        )
        try:
            while server.is_running:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
        return 0

    return serve_stdio(controller)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "presets":
        return _cmd_presets(show_variants=bool(getattr(args, "variants", False)))
    if args.command == "reveal":
        return _cmd_reveal(args)
    if args.command == "plan":
        return _cmd_plan(args)
    if args.command == "redevelop-crops":
        return _cmd_redevelop_crops(args)
    if args.command == "mcp":
        return _cmd_mcp(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
