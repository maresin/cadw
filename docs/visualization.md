# Подсистема визуализации CADW (`cadw.viz`)

## 1. Установка зависимостей и офлайн-режим JS

Базовый пакет `cadw-framework` включает `matplotlib`, `seaborn` и `plotly`. Для экспорта графиков Plotly в статические PNG (в больших галереях) и работы с `pyecharts` установите:

```bash
uv add kaleido pyecharts
```

Для 100% автономной работы интерактивных графиков **Apache ECharts** без доступа к CDN выполните один раз:

```python
from cadw.viz import install_echarts_js
install_echarts_js()  # скачивает и кэширует echarts.min.js (~1 МБ) в ~/.cache/cadw/
```

## 2. Темы оформления (`CADW_LIGHT`, `CADW_DARK`, `CADW_SCIENTIFIC`) и режимы рендера

Переключение темы применяется одновременно ко всем трём рендерам (`Matplotlib`, `Plotly`, `ECharts`), включая боковые цветовые шкалы (`Colorbar`) и нативные passthrough-методы:

```python
from cadw.viz import set_theme, set_render_mode

set_theme("dark")          # "light" (по умолчанию) | "dark" | "scientific" (Okabe-Ito)
set_render_mode("png")     # "interactive" (HTML/JS) | "png" (компактные растровые изображения)
```

### Дизайн-токены
- **Дискретная 6-цветная палитра:** `#3B82F6` (Blue), `#14B8A6` (Teal), `#F43F5E` (Coral), `#A855F7` (Violet), `#F59E0B` (Amber), `#64748B` (Slate).
- **Последовательная шкала (Sequential):** `#F8FAFC → #60A5FA → #1E3A8A` (Light) / `#1E293B → #1D4ED8 → #38BDF8` (Dark).
- **Расходящаяся шкала (Diverging):** `#F43F5E → #F8FAFC/#1E1E1E → #3B82F6`.
- **Прозрачный фон холста (`transparent_bg=True`):** графики сливаются с фоном VS Code Dark+ / Light+ и JupyterLab без контрастной рамки.
- **Типографика и сетка:** заголовок выровнен влево, засечки осей отключены (`length=0`), сетка `0.8px` пунктирная только по оси значений, горизонтальная легенда сверху слева.

## 3. Галереи примеров
- `examples/cadw_viz_gallery_light.ipynb` — полная галерея всех 28 аналитических OOC-графиков и passthrough-топологий в светлой теме (компактный режим `set_render_mode("png")`).
- `examples/cadw_viz_gallery_dark.ipynb` — та же галерея в тёмной теме VS Code Dark+.
- `examples/cadw_viz_interactive_js.ipynb` — компактная проверка живой JS-интерактивности Plotly и ECharts (`set_render_mode("interactive")`).
