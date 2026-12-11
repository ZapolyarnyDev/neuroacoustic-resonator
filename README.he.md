# Neuroacoustic Resonator

[English](README.md) · [Русский](README.ru.md) · [العربية](README.ar.md) · עברית

[![CI](https://github.com/ZapolyarnyDev/neuroacoustic-resonator/actions/workflows/ci.yml/badge.svg)](https://github.com/ZapolyarnyDev/neuroacoustic-resonator/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<div dir="rtl">

שדה ניסיוני של מתנדים פאזיים מצומדים, עם חילוף חומרים מקומי ופלסטיות, המוזן
בצליל. ניתן להקליט את מצבי השדה כזרמי Sound Protocol v0 ולהפוך אותם לצליל. זה
אינו מודל שפה, והפרויקט אינו מדגים כרגע שפה, קוגניציה או מושגים אקוסטיים נלמדים.

## מצב נוכחי

בשדה הנוכחי אות הקלט אינו מגיע לאזור הפלט. תגובת הפלט לכל גירוי זהה לבקרת
השקט, וההפרעה דועכת פי 50–100 בכל עמודה. תוצאת הפיילוט הקודמת (<span dir="ltr">`0.542`</span>
cross-seed balanced accuracy, תג <span dir="ltr">`v0-baseline`</span>) נבעה מהזנת הצליל ישירות לאזור
האסוציאטיבי; בלעדיה גם השדה וגם שדה ללא צימוד אינם מראים אות
([דוח](experiments/reports/2026-11-06-9748330.md)).

## התקנה

נדרשים Python 3.13,‏ [uv](https://docs.astral.sh/uv/) ו־[just](https://just.systems/).

</div>

```bash
just sync
just preview
uv run neuroacoustic generate-stimuli --output outputs/stimuli/dev
just causal-run
```

<div dir="rtl">

תוצרים נוצרים ב־<span dir="ltr">`experiments/`</span> וב־<span dir="ltr">`outputs/`</span> ואינם נכנסים למאגר כברירת מחדל.

## פקודות

הריצו <span dir="ltr">`just`</span> כדי להציג את המתכונים הציבוריים הנוכחיים.

## רישיון

[MIT](LICENSE)

</div>
