# Neuroacoustic Resonator

[English](README.md) · [Русский](README.ru.md) · العربية · [עברית](README.he.md)

[![CI](https://github.com/ZapolyarnyDev/neuroacoustic-resonator/actions/workflows/ci.yml/badge.svg)](https://github.com/ZapolyarnyDev/neuroacoustic-resonator/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<div dir="rtl">

حقل تجريبي من المذبذبات الطورية المقترنة، ذو أيض موضعي ولدونة، يُغذّى بالصوت.
يمكن تسجيل حالات الحقل كتدفقات Sound Protocol v0 وتحويلها إلى صوت. هذا ليس
نموذجًا لغويًا، ولا يُظهر المشروع حاليًا لغةً أو إدراكًا أو مفاهيم صوتية مُتعلَّمة.

## الحالة الراهنة

في الحقل الحالي لا تصل إشارة الدخل إلى منطقة الخرج. استجابة الخرج لكل مُحفِّز
مطابقة لضابط الصمت، ويخمد الاضطراب بمعامل 50–100 في كل عمود. النتيجة التجريبية
السابقة (<span dir="ltr">`0.542`</span> cross-seed balanced accuracy، الوسم <span dir="ltr">`v0-baseline`</span>) نتجت عن تغذية
الصوت مباشرةً إلى المنطقة الترابطية؛ ومن دونها لا يُظهر أيٌّ من الحقل والحقل غير
المقترن أي إشارة ([التقرير](experiments/reports/2026-11-06-9748330.md)).

## الإعداد

يتطلب Python 3.13 و[uv](https://docs.astral.sh/uv/) و[just](https://just.systems/).

</div>

```bash
just sync
just preview
uv run neuroacoustic generate-stimuli --output outputs/stimuli/dev
just causal-run
```

<div dir="rtl">

تُكتب المخرجات المولَّدة في <span dir="ltr">`experiments/`</span> و<span dir="ltr">`outputs/`</span> ولا تُضاف إلى المستودع افتراضيًا.

## الأوامر

شغّل <span dir="ltr">`just`</span> لعرض الوصفات العامة الحالية.

## الترخيص

[MIT](LICENSE)

</div>
