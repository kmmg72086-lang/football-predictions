# منصة تحليل كرة القدم

مشروع Python ينشئ صفحة عربية تفاعلية لعرض مباريات كرة القدم القادمة وتقديرات احتمالات النتائج والأهداف والركنيات والبطاقات، مع سجل واختبارات تاريخية للنموذج.

> **تنبيه:** المخرجات احتمالات إحصائية وليست ضمانًا لنتيجة مباراة أو توصية مراهنة. جودة التوقع تعتمد على اكتمال وحداثة البيانات.

## المتطلبات

- Python 3.10 أو أحدث (إعداد GitHub Actions يستخدم Python 3.12).
- Git مثبت على الجهاز لجلب مستودعات بيانات المباريات.

## التشغيل محليًا

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python football_model.py fetch
python football_model.py update
python football_model.py espn
python football_model.py enrich
python football_model.py backtest
python football_model.py site --days 10 --out public/index.html
```

بعد الإنشاء افتح `public/index.html` في المتصفح. بعض مصادر البيانات اختيارية؛ إذا تعذر مصدر خارجي فقد لا تتوفر كل تفاصيل المباراة.

## النشر على GitHub Pages

ملف `.github/workflows/update.yml` يشغّل تحديث البيانات وبناء الصفحة ثم ينشر مجلد `public` تلقائيًا. لتفعيل النشر: افتح إعدادات المستودع في GitHub ثم **Pages** واختر **GitHub Actions** كمصدر النشر. ويمكن تشغيل سير العمل يدويًا من تبويب **Actions**.

## المسابقات والبيانات

المحرك الحالي يعرّف الدوريات الأوروبية وبعض دوريات الدرجة الثانية والدوري السعودي وبطولات UEFA. **الدوري المصري غير مضاف في نسخة المحرك الحالية**؛ إضافته تتطلب مصدرًا موثوقًا لنتائج ومواعيد الدوري المصري وتوحيد أسماء الفرق، لذلك لا نعرضه على أنه مدعوم قبل دمج مصدر واختباره.

## مكونات المشروع

- `football_model.py`: جلب البيانات، بناء النماذج، الاختبار التاريخي، وتوليد صفحة الموقع وملف JSON.
- `.github/workflows/update.yml`: تحديث ونشر آلي عبر GitHub Actions.
- `requirements.txt`: مكتبات Python المطلوبة.
- `tests/`: اختبارات أساسية لمقاييس تقييم النموذج.

## ملاحظات مهمة

- لا تضع مفاتيح API أو كلمات مرور داخل ملفات المشروع أو المستودع. استخدم GitHub Secrets عند إضافة مصدر يحتاج مفتاحًا.
- شغّل الاختبارات قبل نشر أي تعديل: `python -m unittest discover -s tests -v`.
- احتفظ بنسخة من المستودع الأصلي قبل استبدال أي ملفات.
