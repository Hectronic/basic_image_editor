# Editor de Imágenes Básico

Una aplicación de escritorio de edición de imágenes minimalista, rápida y ligera, construida con Python y PyQt6.

Este proyecto nació de la necesidad de tener un editor simple que haga las cosas rápidas que suelo necesitar. No quiero usar GIMP para tareas sencillas, ni aspiro a que esto sea un reemplazo de GIMP.

## Características

-   **Lienzo Responsivo y Estudio Multi-Pestaña**: Visualización y edición fluida con caché multinivel e historial completo de Deshacer/Rehacer.
-   **Revelador RAW de 16 bits v3.0 (`float32` nativo 24 MP)**: Soporte nativo para `.ARW`, `.CR2`, `.CR3`, `.NEF`, `.DNG`, `.RAF`, `.ORF` con demosaicing `AHD`, `FBDD` adaptativo por ISO EXIF, curvas de 16 bits (`65 536` niveles sin *banding*), Denoise YCbCr guiado + NLM residual 1:1, enfoque HD de doble escala con *coring* y exportación a resolución nativa completa (`JPEG q=96 4:4:4`).
-   **Revelado por Línea de Comandos (CLI Headless)**: Revelado por lotes y sesiones completas sin abrir la GUI mediante `./reveal.sh` o `python3 main.py` (`reveal`, `plan`, `redevelop-crops`, `presets`), con filtrado por números de foto (`--ids`), enderezado automático, múltiples encuadres, formato 1:1 para Instagram, hojas de contacto, recetas JSON y re-revelado sub-píxel SIFT desde RAW.
-   **Galería de Presets Fotográficos HD (Motor Unificado GUI + CLI)**: 10 presets curados de estudio idénticos a `presets_revelado.json` (`Electric Chroma HD`, `Moderna Definida HD`, `Editorial Viva HD`, `Kodachrome 64 Cine`, `Blanco y Negro Platino HD`, `CineStill 800T Halación`, `Desaturado Selectivo Platino`, `Clásica Documental / Reportaje`, `NatGeo Wildlife HD`, `BBC Earth Golden Canopy`) con claridad/antineblina, split-toning, vibrance, halación especular, viñeta, miniaturas en vivo, deslizador de intensidad 0–100% y creación de presets personalizados.
-   **Controles de Estudio en GUI**: Enderezado fino (`±15°` con `Lanczos4` y botón `📏 Enderezar` automático), Claridad, Antineblina, Intensidad de Color y diálogo integrado `📂 Lote RAW` para revelar sesiones completas desde la interfaz gráfica.
-   **Asistente Inteligente de Revelado**: Diagnóstico automático de escena e histograma, Auto-Revelado en 1 clic (`Ctrl+R`), Encuadre Inteligente 1:1 para Instagram y Limpiador de marcas de agua IA / C2PA y remolino.
-   **Chat IA Conversacional 100% Integrado con Qwen (`0.5B Foto v1 Fine-Tuned` / `0.5B` / `1.5B`)**: Agente ejecutado directamente en proceso mediante `llama-cpp-python` y modelos GGUF locales (`models/qwen2.5-0.5b-photo-v1.gguf` entrenado específicamente para revelado fotográfico, más los modelos base `qwen2.5-0.5b-instruct.gguf` y `qwen2.5-1.5b-instruct.gguf` con descarga automática bajo demanda), sin necesidad de Ollama ni servicios externos.
-   **Pipeline Portable de Fine-Tuning (`training/`)**: Datasets sintéticos basados en sesiones reales de revelado, entrenamiento QLoRA 4-bit optimizado para GPUs de 6 GB (`ChunkedSFTTrainer`), alternativa Apple Silicon MLX, fusión FP16, exportación a GGUF `Q4_K_M` y benchmark holdout automatizado (ver [`training/README.md`](training/README.md)).
-   **Transformaciones, Dibujo Vectorial y Eliminación de Fondo IA**: Rotar, voltear, recortar, anotar (lápiz, flechas, formas, texto) y eliminar el fondo con `rembg`.
-   **Tema Oscuro**: Interfaz de usuario moderna y limpia.

## Capturas de Pantalla

![Página de Inicio](screenshots/home.png)
![Vista del Editor](screenshots/editor.png)

## Instalación y Uso

Clona el repositorio y ejecuta el script proporcionado:

```bash
./run.sh
```

Este script automáticamente:
1.  Creará un entorno virtual (`venv`).
2.  Instalará las dependencias necesarias desde `requirements.txt`.
3.  Iniciará la aplicación.

### Instalación Manual

Si prefieres ejecutarlo manualmente:

1.  Crea un entorno virtual:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
2.  Instala las dependencias:
    ```bash
    pip install -r requirements.txt
    ```
3.  Ejecuta la aplicación:
    ```bash
    python3 main.py
    ```

### Revelado por Línea de Comandos (CLI)

Puedes revelar fotos sueltas o sesiones completas a resolución nativa 24 MP `float32` sin abrir la interfaz gráfica usando `./reveal.sh` (o `python3 main.py <subcomando>`):

```bash
# 1. Listar todos los presets disponibles (curados y personalizados)
./reveal.sh presets

# 2. Revelar fotos concretas de una sesión con estructura completa (tal cual, presets, 1:1, hojas de contacto y RAWs)
./reveal.sh reveal ../sesiones/2026-12-04_mercados_pescados_verduras \
  --ids 5745 5746 5769 5853 \
  --presets auto \
  --auto-straighten \
  --session-layout \
  --workers 3

# 3. Generar una receta JSON editable para afinar ángulos, recortes y presets por foto
./reveal.sh plan ../sesiones/mi_sesion_raw -o sesion_recipe.json
./reveal.sh reveal --recipe sesion_recipe.json --session-layout --workers 3

# 4. Re-revelar recortes JPG existentes desde sus RAW originales recuperando el encuadre exacto (SIFT + NCC)
./reveal.sh redevelop-crops ../sesiones/2026-11-22_parque_monos/seleccion_mejores/DSC05500_especial \
  --raw-dir ../sesiones/2026-11-22_parque_monos \
  --dry-run
```

## Requisitos

-   Python 3.10+
-   PyQt6
-   Pillow

## Licencia

Este proyecto está licenciado bajo la Licencia GPL-3.0-o-posterior. Consulta el archivo [LICENSE](LICENSE) para más detalles.

---

> Esta aplicación ha sido vibecodeada usando **Antigravity** en Diciembre - Enero de 2026.

