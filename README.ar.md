# 🎛️ Neuroacoustic Resonator

[English](README.md) · [Русский](README.ru.md) · العربية · [עברית](README.he.md)

<div dir="rtl">

هل تستطيع شبكة من المذبذبات المترابطة التعرّف على تسجيلات جديدة لأصوات
سبق أن سمعتها؟ نُدخل الصوت من إحدى الحافتين ونبحث بعد فترة صمت عن نمط
يمكن تمييزه عند الحافة الأخرى.

## ⚙️ كيف يعمل؟

يغيّر الصوت أطوار المذبذبات عند حافة الإدخال. ويؤثر كل مذبذب في جيرانه.
عند حافة الخرج، يولّد المركّب نغمة بناءً على متوسط التردد ومدى تطابق الأطوار.

## 🧪 نتيجة التجربة

في الاختبار على شبكة 32 × 32 عند [471e6f7](https://github.com/ZapolyarnyDev/neuroacoustic-resonator/commit/471e6f76af7c675afdc8b4bd7937de21d3712648)،
أمكن تمييز أربعة أصوات اصطناعية عند الإدخال. وفي المقارنات الأربع والعشرين
تطابقت قياسات الخرج مع نتائج التشغيل في الصمت. بلغت الدقة المتوازنة
في تجربة سابقة 0.542 (مقابل 0.25 للتخمين) حين دخل الصوت مباشرة إلى وسط الشبكة.

[الاختبار المقارن](experiments/reports/2026-11-06-9748330.md) · [التجربة السابقة](experiments/reports/2026-11-06-8e0a8d9.md)

## ▶️ التشغيل المحلي

تحتاج إلى Python 3.13 و[uv](https://docs.astral.sh/uv/) و[just](https://just.systems/).
شغّل الأوامر التالية من المجلد الرئيسي للمستودع.

</div>

```sh
just sync
just preview
uv run neuroacoustic generate-stimuli --output outputs/stimuli/dev
just causal-run
```

<div dir="rtl">

بعد إنشاء ملفات WAV، يكفي تشغيل <span dir="ltr">`just causal-run`</span> لإعادة استخدامها.
[استخدام مجموعة أصوات أخرى](experiments/README.md).

</div>
