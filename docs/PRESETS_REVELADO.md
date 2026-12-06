# Biblioteca de Presets de Revelado RAW 16-bit (Sony α6000) — Motor Nativo 24 MP Float32 (v3.0)

Esta guía documenta todos los presets de revelado unificados en [`src/processing/presets_catalog.json`](../src/processing/presets_catalog.json), ejecutables directamente desde la **GUI** (`./run.sh`), el **CLI** (`./reveal.sh`) y [`scripts/presets_revelado.py`](../scripts/presets_revelado.py), destacando en primer lugar **los 3 presets favoritos**.

> **Actualización v3.0 (Motor Nativo 24 MP `float32` Unificado GUI + CLI)**: Todo el catálogo y el motor residen en `basic_image_editor/` ([`src/processing/raw_developer.py`](../src/processing/raw_developer.py) y [`src/processing/preset_engine.py`](../src/processing/preset_engine.py)), operando íntegramente a resolución nativa 1:1 en `float32` sin cuantización previa a 8 bits ni reducción de luminancia a `w//2`, leyendo automáticamente el ISO EXIF del `.ARW` (`FBDD Off` y cero suavizado de luminancia en ISO ≤ 400; NLM 1:1 en residuo perceptual a partir de ISO 640; rotación `INTER_LANCZOS4`).

---

## ★ PRESETS DESTACADOS (Tus Favoritos en `seleccion/`)

De las 9 fotografías que seleccionaste en `fav_insta/revelados_definidos_y_modernos/seleccion/`, **6 corresponden al preset `electric_chroma_hd` (`m3`)**, **2 al preset `editorial_viva_intima_hd` (`m2`)** y **1 al preset `moderna_definida_hd` (`m1`)**.

### 1. ★ `electric_chroma_hd` (`m3_experimental_electric_chroma`) — *Tu Preset Estrella Principal (6/9 fotos)*
- **Fotos donde lo elegiste**: `DSC05213` (Diosa Guerrera), `DSC05232` (Perfil y Llama), `DSC05321` (Trompetista), `DSC05379` (Vendedor Nocturno), `DSC05402` (Viajero en el Techo del Tren) y `DSC05440` (Siluetas a Contraluz).
- **Qué lo hace único**:
  - **Cero grano artificial + Denoise Non-Local Means (`nlm_h=11`)**: Limpia por completo el ruido de alto ISO en sombras y fondos manteniendo bordes ultra nítidos.
  - **Contraste cromático Zafiro / Oro Eléctrico**: Sombras viradas hacia azul zafiro/índigo profundo (`shadow_rgb = (-0.025, -0.002, +0.038)`) frente a altas luces cálidas y eléctricas en ámbar/oro líquido (`highlight_rgb = (+0.032, +0.014, -0.020)`).
  - **Resplandor especular limpio (`specular_glow`)**: Halo óptico suave (`threshold=0.78, strength=0.14`) en llamas, metales y luces de escenario sin ensuciar los negros (`blacks=-0.018`, `contrast=0.28`).
  - **Protección de gamut (`red_tame=0.22`)**: Evita que los rojos o luces de neón se quemen.

### 2. ★ `editorial_viva_intima_hd` (`m2_editorial_viva_encuadre_alt`) — *Especial Retratos y Ofrendas Sin Quemar (2/9 fotos)*
- **Fotos donde lo elegiste**: `DSC05230` (Ofrenda de Velas) y `DSC05366` (Retrato Mirada y Estatua de Kali).
- **Qué lo hace único**:
  - **Protección máxima anti-quemado (`unclipped_raw=True`, `red_tame=0.30..0.46`, `highlight_rolloff=0.20..0.28`)**: Conserva todos los pliegues de seda en rojos intensos y bordados dorados bajo focos directos.
  - **Reducción de grano extrema (`nlm_h=13..14`, `chroma=34..36`, `luma=28..30`)** combinada con máscara de enfoque calculada sobre luminancia suavizada ($\sigma=2.0$) para que la piel y las paredes del fondo queden sedosas mientras ojos, pestañas y joyas resaltan con máxima definición.
  - **Encuadre `1:1` íntimo/cercano** centrado en miradas y gestos con tonos editoriales limpios (`shadow_rgb = (-0.010, +0.006, +0.016)`, `highlight_rgb = (+0.014, +0.008, -0.008)`).

### 3. ★ `moderna_definida_hd` (`m1_moderna_definida_HD`) — *Documental Puro de Alta Definición (1/9 fotos)*
- **Foto donde lo elegiste**: `DSC05436` (Llegada del Tren Repleto bajo el Viaducto).
- **Qué lo hace único**:
  - **Fidelidad documental moderna sin grano**: Balance de blancos neutro, rescate profundo de sombras bajo estructuras de hormigón (`shadows=+0.46`, `ev=+0.26`), microcontraste limpio (`clarity=0.38`, `dehaze=0.16`) y negros firmes (`blacks=-0.015`).

---

## Otros Presets de la Colección (Secundarios / Clásicos / Experimentales)

| Clave del Preset | ID Original | Estilo y Uso Recomendado |
| :--- | :--- | :--- |
| `selectivo_platino_hd` | `m4_experimental_selectivo_platino` | **Aislamiento Cromático & Platino HD**: Mantiene e intensifica los rojos/dorados/cálidos (`warm_boost=1.18`) mientras desatura el entorno hacia un monocromo frío de platino líquido (`cool_desat=0.80`). |
| `clasica_documental_reportaje` | `v1_clasica_documental` | **Clásica Documental**: Revelado equilibrado y luminoso para reportaje general en exterior (`dehaze=0.28`, `vibrance=0.36`). |
| `kodachrome_64_cine` | `v2_creativa_kodachrome_cine` | **Kodachrome 64 Cálido**: Estética cinematográfica cálida con altas luces doradas y sombras suaves. |
| `cinestill_800t_halacion` | `v3_creativa_cinestill_800T` | **CineStill 800T Nocturno**: Contraste tungsteno teal/ámbar con halación cálida pronunciada (`strength=0.24`) en velas y farolas. |
| `blancoynegro_platino_hd` | `v4_blancoynegro_platino_hd` | **Blanco y Negro Platino HD**: Monocromo de alto microcontraste (`clarity=0.56`, `contrast=0.36`) sin grano. |
| `natgeo_wildlife_hd` | `v5_natgeo_wildlife_hd` | **Documental de Naturaleza (NatGeo Wildlife HD)**: Textura ultra nítida de pelaje y corteza (`fine_amount=0.62`, `clarity=0.44`), verdes orgánicos profundos y contraste editorial. |
| `bbc_earth_golden_canopy` | `v6_bbc_earth_golden_canopy` | **Documental Fauna Luz Dorada (BBC Earth)**: Estética cinematográfica cálida de dosel con sombras verde-bosque sutiles y halo dorado suave en altas luces. |

---

## Cómo Usar los Presets desde Terminal (CLI de `basic_image_editor`)

```bash
# Ver la lista unificada de presets (GUI + CLI):
./reveal.sh presets

# Revelar fotos concretas de una sesión con estructura completa (tal cual, presets, 1:1, contacto y RAWs):
./reveal.sh reveal <RUTA_SESION> \
  --ids 5745 5746 5769 --presets auto --auto-straighten --session-layout --workers 3

# Aplicar un preset concreto en formato original (3:2) o 1:1:
./reveal.sh reveal ruta/a/foto.ARW --presets electric_chroma_hd --insta-1x1

# Compatibilidad con el helper clásico de presets:
python3 scripts/presets_revelado.py --list
```
