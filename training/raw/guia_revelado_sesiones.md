# Guía de Dominio Sintético — Sesiones de Revelado RAW 16-bit (`Basic Image Editor` v3.0)

> Documento 100 % sintético (sin PII ni secretos) que resume las decisiones fotográficas recurrentes en sesiones de revelado con Sony α6000 24 MP.

## Reglas del Motor v3.0 (Cero Pérdida de Resolución)
- Demosaicing 16-bit `AHD`, `HighlightMode.Blend` y `FBDD` adaptativo (`Off` en ISO ≤ 800, `Light` en ISO ≥ 1000).
- Curvas tonales en `float32` de 16 bits (`65 536` niveles) para evitar *banding* en sombras, con negros anclados (`toe-guard`).
- Limpieza de ruido guiada en YCbCr `float32`: en ISO ≤ 400 cero desenfoque de luminancia; en ISO ≥ 640 NLM residual 1:1 en gamma perceptual (nunca `w//2`).
- Enfoque de doble escala (`r=0.75` + `r=1.65`) con *soft coring* adaptado al ISO EXIF.
- Rotaciones con `INTER_LANCZOS4` y guardado JPEG `quality=96`, submuestreo `4:4:4`.

## Criterios por Tipo de Escena
- **Mercados (pescados, verduras, puestos con contraste fuerte):** `moderna_definida_hd` o `clasica_documental_reportaje` para fidelidad, `kodachrome_64` para calidez documental, `clarity` + `dehaze` para realzar escamas y colores, `editorial_viva_hd` para retratos de vendedores.
- **Nocturno urbano y neones (calles, puestos de comida, Chinatown):** `electric_chroma_hd` (zafiro y oro con brillo especular) o `cinestill_800t` (halación cálida), bajando altas luces (`highlights > 0`) y limpiando ruido sin destruir detalles.
- **Fauna y parques a ISO alto (monos, aves, vegetación en sombra):** `natgeo_wildlife_hd` para máximo detalle en pelaje y corteza, `bbc_earth_golden_canopy` para luz cálida de dosel, denoise moderado respetando microtextura.
- **Fuego, cascos rojos y acentos cálidos (simulacros, velas, saris):** `editorial_viva_hd` para evitar quemado en rojos saturados, `selectivo_platino_hd` para aislar llamas o detalles rojos sobre fondo monocromo platino.
- **Trenes, arquitectura, siluetas y geometría:** `blancoynegro_platino_hd` para contraluces y líneas dramáticas, `auto_straighten` o `straighten_angle` para nivelar vías, puentes y horizontes.
- **Imágenes editadas con IA / murales:** acción `clean_ai` para eliminar marcas C2PA y patrón de remolino, y `smart_crop_1x1` para encuadre cuadrado 1:1 de Instagram.
