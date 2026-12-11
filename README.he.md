# 🎛️ Neuroacoustic Resonator

[English](README.md) · [Русский](README.ru.md) · [العربية](README.ar.md) · עברית

<div dir="rtl">

האם רשת של מתנדים מצומדים יכולה לזהות הקלטות חדשות של צלילים שכבר שמעה?
מזינים צליל בקצה אחד ובודקים אם אחרי הפסקה נשאר בקצה האחר דפוס שאפשר לזהות.

## ⚙️ איך זה עובד?

הצליל משנה את הפאזות של המתנדים בקצה הקלט. כל מתנד משפיע על שכניו.
בקצה הפלט, הסינתיסייזר מפיק צליל לפי התדר הממוצע ומידת ההתאמה בין הפאזות.

## 🧪 תוצאת הניסוי

בבדיקה על רשת בגודל 32 × 32 בקומיט [471e6f7](https://github.com/ZapolyarnyDev/neuroacoustic-resonator/commit/471e6f76af7c675afdc8b4bd7937de21d3712648)
היה אפשר להבחין בין ארבעה צלילים סינתטיים בקלט. בכל 24 ההשוואות
מדידות הפלט היו זהות לאלה שהתקבלו בהרצה עם שקט. בניסוי מוקדם, כשהצליל
הוזן ישירות למרכז הרשת, הדיוק המאוזן היה 0.542 (לעומת 0.25 בניחוש).

[הניסוי עם בקרת השקט](experiments/reports/2026-11-06-9748330.md) · [הניסוי המוקדם](experiments/reports/2026-11-06-8e0a8d9.md)

## ▶️ הרצה מקומית

נדרשים Python 3.13,‏ [uv](https://docs.astral.sh/uv/) ו־[just](https://just.systems/).
הריצו את הפקודות מתיקיית השורש של המאגר.

</div>

```sh
just sync
just preview
uv run neuroacoustic generate-stimuli --output outputs/stimuli/dev
just causal-run
```

<div dir="rtl">

לאחר יצירת קובצי ה־WAV, הריצו <span dir="ltr">`just causal-run`</span> כדי להשתמש בהם שוב.
[שימוש בערכת צלילים אחרת](experiments/README.md).

</div>
