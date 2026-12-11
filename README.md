# ایجنت‌های هشدار ستاپ‌های معاملاتی کریپتو

- `setup1/`: واگرایی RSI روزانه روی زون + شکست خط روند ۴ ساعته
- `setup2/`: ستاپ دوم (توضیحات در README همان پوشه)

هر ایجنت هر ساعت روی GitHub Actions اجرا می‌شود و در تلگرام هشدار می‌دهد. معامله‌ای انجام نمی‌دهد.

## تنظیم تلگرام
Settings → Secrets and variables → Actions → New repository secret:
- `TELEGRAM_BOT_TOKEN`: توکنی که BotFather داده
- `TELEGRAM_CHAT_ID`: عدد Id که @userinfobot می‌دهد (قبلش یک پیام به ربات خودت بفرست)

تست: تب Actions → یکی از workflowها → Run workflow
