# Supervisely app: car destroyer

[![Project](https://img.shields.io/badge/Project-AutoInspect-black?logo=github)](https://github.com/DedovInside/AutoInspect/tree/ml/ml)

![logo-ml.png](https://raw.githubusercontent.com/brshtsk/SuperviselyPartsTags/main/img/logo-ml.png)

Приложение генерирует синтетические повреждения на размеченных деталях автомобиля и сохраняет новые изображения в целевой датасет Supervisely. Polygon-разметка деталей не изменяется: генератор меняет только изображение.

## Что делает

- создает несколько damaged-вариантов для изображений из исходного датасета;
- накладывает локальные повреждения внутри маски детали или union mask соседних деталей;
- поддерживает `light`, `medium` и `heavy` режимы;
- генерирует царапины, вмятины, потертости, трещины стекла и повреждения оптики;
- поддерживает PNG overlays с alpha-channel;
- добавляет image-level tags `synthetic_damage`, `damage_types`, `generator_version`.

## Повреждения

- `ScratchRenderer` рисует группы кривых царапин со светлой центральной линией и слабой темной каймой.
- `DentRenderer` добавляет локальные soft-вмятины с тенью и бликом.
- `ScuffRenderer` добавляет потертости и scrape-эффекты.
- `GlassCrackRenderer` генерирует трещины только на стеклянных деталях.
- `PngOverlayRenderer` накладывает PNG overlays с масштабированием, поворотом, коррекцией яркости/контраста и clipping по target mask.

## Smart distribution

Генератор учитывает тип детали по имени класса:

- стекла: `windshield`, `front-window`, `back-window`, `*-window`;
- оптика: `headlight`, `tail-light`, `fog-light`, `reflector`, `side-marker`;
- остальные детали: кузов, молдинги, колеса и прочие элементы.

`glass_cracks` применяются только к glass mask, `lamp_broken` - только к lamp mask. Для смешанных union mask специальные overlays накладываются отдельно на соответствующую часть.

## PNG overlays

```text
assets/damage_overlays/
  scratches/
  scuffs/
  glass_cracks/
  lamp_broken/
  dents/
```

Поддерживаются PNG с alpha-channel. Файлы без прозрачности пропускаются. Если overlays выключены или папки пустые, приложение использует процедурную генерацию.

## Демо-скриншоты

### Интерфейс приложения

![interface.png](https://raw.githubusercontent.com/brshtsk/SuperviselyCarDestroyer/main/img/interface.png)

### До и после наложения повреждений

![demo_1.png](https://raw.githubusercontent.com/brshtsk/SuperviselyCarDestroyer/main/img/demo_1.png)

![demo_2.png](https://raw.githubusercontent.com/brshtsk/SuperviselyCarDestroyer/main/img/demo_2.png)

![demo_3.png](https://raw.githubusercontent.com/brshtsk/SuperviselyCarDestroyer/main/img/demo_3.png)
