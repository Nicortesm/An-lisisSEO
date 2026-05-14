# Análisis SEO / DECODE Indra Colombia

Repositorio con el script principal para el análisis integral de huella digital de Indra Colombia.

## Archivo principal

- `decode_indra_colombia.py`: script exportado desde Colab para ejecutar el pipeline DECODE.

## Qué genera

El script produce cuatro entregables principales:

1. Dashboard forense interactivo en HTML.
2. Mapa de actores.
3. Matriz de riesgo reputacional.
4. Matriz de territorios nativos.

También exporta un Excel maestro y CSVs por entregable.

## Instalación local

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
python decode_indra_colombia.py
```

En Google Colab, también puedes abrir el archivo y ejecutar las celdas/secciones en orden.

## Nota

El script incluye un modo demo/fallback con datos sintéticos si no logra hacer scraping en vivo. Para producción se recomienda conectar fuentes profesionales como SerpApi, Brandwatch, Talkwalker o Meltwater, y revisar cumplimiento de robots.txt, términos de servicio y Ley 1581 de 2012.

## Análisis ABM por perfil (persona-level)

Se agregó un script específico para análisis ABM de personas (no compañía):

- `abm_profile_analysis.py`

### Qué hace

1. Recibe un CSV con `nombre` y `empresa` (y opcionalmente `rol`, `notas_linkedin`, `notas_propias`, etc.).
2. Consolida texto por persona con lo recolectado en LinkedIn y notas propias.
3. Calcula NLP por perfil: unigramas, bigramas y trigramas.
4. Puntúa dolores (`pains`) e intereses (`interests`) con taxonomías base editables.
5. Genera resumen individual por persona y exporta CSV + JSON.

### Ejecución

```bash
python abm_profile_analysis.py --input perfiles_ejemplo.csv --output-dir ./abm_outputs
```

### Salidas

- `abm_outputs/analisis_abm_perfiles.csv`
- `abm_outputs/analisis_abm_perfiles.json`
