# Editor d'Imáxenes Básicu

Una aplicación d'escritoriu d'edición d'imáxenes minimalista, rápida y llixera, construyida con Python y PyQt6.

Esti proyeutu nació de la necesidá de tener un editor simple que faiga les coses rápides que suelo necesitar. Nun quiero usar GIMP pa xeres sencielles, nin aspiro a qu'esto sía un reemplazu de GIMP.

## Carauterístiques

* **Llenzu Adaptable y Estudiu Multi-Llingüeta**: Visualización y edición fluida d'imáxenes con caché multinivel ya historial interactivu de Desfacer/Refacer con saltu direutu a cualquier puntu.
* **Revelador RAW de 16 bits v3.0 (`float32` nativu 24 MP)**: Soporte nativu pa `.ARW`, `.CR2`, `.CR3`, `.NEF`, `.DNG`, `.RAF`, `.ORF` con demosaicing `AHD`, `FBDD` adaptativu por ISO EXIF, curves de 16 bits (`65 536` niveles ensin *banding*), Denoise YCbCr guiáu + NLM residual 1:1, enfoque HD de doble escala y esportación a resolución nativa completa (`JPEG q=96 4:4:4`).
* **Reveláu por Llinia de Comandos (CLI Headless)**: Reveláu por llotes y sesiones completes ensin abrir la GUI con `./reveal.sh` o `python3 main.py` (`reveal`, `plan`, `redevelop-crops`, `presets`).
* **Galería de Presets Fotográficos HD (Motor Unificáu GUI + CLI)**: 10 presets curaos d'estudiu (`presets_catalog.json`) con miniatures en direuto, deslizador d'intensidá 0–100% y creación de presets personalizaos.
* **Asistente Intelixente de Reveláu**: Diagnósticu automáticu d'escena, Auto-Reveláu n'1 clic (`Ctrl+R`), Encuadre Intelixente 1:1 pa Instagram y Llimpiador de marques d'agua IA / C2PA.
* **Chat IA Conversacional Local — Lumen (`Lumen Robusta` y `Lumen Ligera`)**: Axente executáu direutamente en procesu (`💬 Chat IA`, `Ctrl+Shift+I`) con `llama-cpp-python` qu'ufierta namás los nuesos dos modelos fine-tuneaos (**`Lumen Robusta`** de máxima precisión y **`Lumen Ligera`** rápida y compauta) con descarga automática dende GitHub Releases ([`models-v2`](https://github.com/Hectronic/basic_image_editor/releases/tag/models-v2)), ensin precisar d'Ollama nin servicios esternos, con soporte completu pa presets, 13 axustes v3.0, xeometría (enderezáu, recortes `1:1`/`4:5`/`16:9`, xiros, voltiaos) y valoraciones locales `👍`/`👎` pal pipeline de fine-tuning en `training/`.
* **Tresformamientos, Dibuxu Vectorial y Desaniciu de Fondu IA**: Xirar, voltiar, recortar, anotar y desaniciar el fondu con `rembg`.
* **Tema Escuru**: Interfaz d'usuariu moderna y llimpia.

## Captures de Pantalla

![Páxina d'Entamu](screenshots/home.png)
![Vista del Editor](screenshots/editor.png)

## Instalación y Usu

Clona'l repositoriu y executa'l script apurríu:

```bash
./run.sh

```

Esti script automáticamente:

1. Creará una redolada virtual (`venv`).
2. Instalará les dependencies necesaries dende `requirements.txt`.
3. Arrancará l'aplicación.

### Instalación Manual

Si prefieres executalu manualmente:

1. Crea una redolada virtual:
```bash
python3 -m venv venv
source venv/bin/activate

```


2. Instala les dependencies:
```bash
pip install -r requirements.txt

```


3. Executa l'aplicación:
```bash
python3 main.py

```



## Requisitos

* Python 3.10+
* Dependencies en [`requirements.txt`](requirements.txt): `PyQt6`, `Pillow`, `numpy`, `opencv-python`, `rawpy`, `llama-cpp-python`, `rembg`, `onnxruntime`, `pytest`, `pytest-qt`

## Llicencia

Esti proyeutu ta llicenciáu baxo la Llicencia GPL-3.0-o-posterior. Consulta l'archivu [LICENSE](LICENSE) pa más detalles.

---

> Esta aplicación foi vibecodeada usando **Antigravity** n'Avientu - Xineru de 2026.
