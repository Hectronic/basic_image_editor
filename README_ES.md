# Editor de Imágenes Básico

Una aplicación de escritorio de edición de imágenes minimalista, rápida y ligera, construida con Python y PyQt6.

Este proyecto nació de la necesidad de tener un editor simple que haga las cosas rápidas que suelo necesitar. No quiero usar GIMP para tareas sencillas, ni aspiro a que esto sea un reemplazo de GIMP.

## Características

-   **Lienzo Responsivo y Estudio Multi-Pestaña**: Visualización y edición fluida con caché multinivel e historial completo de Deshacer/Rehacer.
-   **Explorador de Carpetas y Tira RAW de Alta Capacidad (`🎞️ Tira`)**: Abre carpetas completas de fotos/RAW (`📁 Carpeta`, `Ctrl+Shift+O`, arrastrar y soltar o `./run.sh <carpeta>`) para navegar entre cientos o miles de imágenes con consumo mínimo de RAM gracias a virtualización Qt, extracción instantánea de miniaturas embebidas RAW (`rawpy.extract_thumb()`), caché LRU acotada, navegación fluida en una única pestaña de sesión (`Alt+Izquierda` / `Alt+Derecha`) con memoria automática de ediciones por foto, filtros (`Todas / Solo RAW / Editadas`), buscador, copiar/pegar ajustes entre fotos y doble clic para abrir en pestaña independiente.
-   **Revelador RAW de 16 bits v3.0 (`float32` nativo 24 MP)**: Soporte nativo para `.ARW`, `.CR2`, `.CR3`, `.NEF`, `.DNG`, `.RAF`, `.ORF` con demosaicing `AHD`, `FBDD` adaptativo por ISO EXIF, curvas de 16 bits (`65 536` niveles sin *banding*), Denoise YCbCr guiado + NLM residual 1:1, enfoque HD de doble escala con *coring* y exportación a resolución nativa completa (`JPEG q=96 4:4:4`).
-   **Revelado por Línea de Comandos (CLI Headless)**: Revelado por lotes y sesiones completas sin abrir la GUI mediante `./reveal.sh` o `python3 main.py` (`reveal`, `plan`, `redevelop-crops`, `presets`), con filtrado por números de foto (`--ids`), enderezado automático, múltiples encuadres, formato 1:1 para Instagram, hojas de contacto, recetas JSON y re-revelado sub-píxel SIFT desde RAW.
-   **Galería de Presets Fotográficos HD (Motor Unificado GUI + CLI)**: 10 presets curados de estudio idénticos a `presets_revelado.json` (`Electric Chroma HD`, `Moderna Definida HD`, `Editorial Viva HD`, `Kodachrome 64 Cine`, `Blanco y Negro Platino HD`, `CineStill 800T Halación`, `Desaturado Selectivo Platino`, `Clásica Documental / Reportaje`, `NatGeo Wildlife HD`, `BBC Earth Golden Canopy`) con claridad/antineblina, split-toning, vibrance, halación especular, viñeta, miniaturas en vivo, deslizador de intensidad 0–100% y creación de presets personalizados.
-   **Controles de Estudio en GUI**: Enderezado fino (`±15°` con `Lanczos4`, `📏 Enderezar` automático y guías en vivo de centro/horizonte configurables), recorte interactivo por proporciones (`Libre`, `1:1`, `4:3`, `4:5`, `3:2`, `16:9`, `⇄ Invertir`, `✨ Auto-centrar` con guías de Tercios 3×3, Cuadrícula 6×6, Proporción Áurea, Diagonales y Centro), Claridad, Antineblina, Intensidad de Color y diálogo integrado `📂 Lote RAW`.
-   **Asistente Inteligente de Revelado**: Diagnóstico automático de escena e histograma, Auto-Revelado en 1 clic (`Ctrl+R`), Encuadre Inteligente 1:1 para Instagram y Limpiador de marcas de agua IA / C2PA y remolino.
-   **Chat IA Conversacional Local — Lumen (`Lumen Robusta` y `Lumen Ligera`)**: Asistente conversacional de primer nivel en proceso (`💬 Chat IA`, `Ctrl+Shift+I`, con `llama-cpp-python` y **sin Ollama** ni servicios externos) que ofrece exclusivamente nuestros dos modelos fine-tuneados para revelado fotográfico — **`Lumen Robusta`** (máxima precisión, ~940 MB) y **`Lumen Ligera`** (rápida y compacta, ~380 MB) — con contrato multi-comando JSON V2 (10 presets, 13 ajustes v3.0, enderezado automático, recortes `1:1`/`4:5`/`5:4`/`3:2`/`2:3`/`16:9`/`9:16` y por caja normalizada, rotaciones 90°/180°, volteos, deshacer/rehacer y presets personalizados), *chips* rápidos, badges de cambios aplicados, inspector JSON opcional, registro local de feedback `👍`/`👎` y descarga automática bajo demanda desde GitHub Releases ([`models-v2`](https://github.com/Hectronic/basic_image_editor/releases/tag/models-v2)).
-   **Pipeline Portable de Fine-Tuning V2 (`training/`)**: Dataset sintético V2 validado (1 059 ejemplos + 60 holdout disjuntos), ingesta automática de valoraciones `👍` locales (`user_feedback.jsonl`), entrenamiento QLoRA 4-bit en GPUs de 6 GB (`ChunkedSFTTrainer` + control térmico), alternativa Apple Silicon MLX, fusión FP16, exportación GGUF `Q4_K_M`, lanzador `./training/scripts/train_v2.sh` y benchmark holdout automatizado (ver [`training/README.md`](training/README.md)).
-   **Borrado y Relleno Contextual IA 100% Local (`🪄 Borrar IA`, `Ctrl+E`)**: Selecciona zonas u objetos a eliminar con pincel interactivo o rectángulo para rellenarlos según el contexto mediante **LaMa ONNX** local (`models/lama_fp32.onnx` con `onnxruntime`, auto-descarga al primer uso y *fallback* offline), preservando el 100 % de la nitidez 24 MP fuera de la máscara con Deshacer/Rehacer y soporte en versiones `.bie_versions.json`.
-   **Transformaciones, Dibujo Vectorial y Eliminación de Fondo IA**: Rotar, voltear, recortar, anotar (lápiz, flechas, formas, texto) y eliminar el fondo con `rembg`.
-   **Versiones No Destructivas sin Exportar (`🔖 +Versión`, `Ctrl+Shift+S`) y Progreso de Exportación**: Guarda múltiples variantes con nombre (presets, ajustes, recortes y rotaciones) en un sidecar ligero `.bie_versions.json` sin generar JPGs pesados, alterna entre versiones en 1 clic y exporta a 24 MP+ en segundo plano con barra de progreso animada y cronómetro en vivo.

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
-   Dependencias en [`requirements.txt`](requirements.txt): `PyQt6`, `Pillow`, `numpy`, `opencv-python`, `rawpy`, `llama-cpp-python`, `rembg`, `onnxruntime`, `pytest`, `pytest-qt`

## Licencia

Este proyecto está licenciado bajo la Licencia GPL-3.0-o-posterior. Consulta el archivo [LICENSE](LICENSE) para más detalles.

---

> Esta aplicación ha sido vibecodeada usando **Antigravity** en Diciembre - Enero de 2026.

