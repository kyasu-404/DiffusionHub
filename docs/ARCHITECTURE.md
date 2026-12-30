# Архитектура

React + TypeScript в Vite. Tailwind, кнопка shadcn/ui (New York), Lucide, локальный Manrope и i18next RU/EN. Vite проксирует /api в FastAPI.

1. GET /api/config сообщает режим, доступность и профили. Клиент показывает баннер симуляции.
2. POST /api/jobs принимает prompt и profile, сохраняет задачу и seed, возвращает 202 с id. Engine.generate получает параметры, seed и функцию записи прогресса. В реестре только Mock (Pillow). Для external, managed и неизвестных режимов ответ 503.
3. GET /api/jobs/{id} возвращает состояние, прогресс и параметры. После done клиент загружает PNG через GET /api/jobs/{id}/image.
4. SQLite хранит PNG как BLOB в одной транзакции с переходом в done. Нумерованные SQL-миграции backend/migrations применяются при старте по PRAGMA user_version. Один процесс API запускает BackgroundTasks. После рестарта running переходит в failed.

Цель — Ubuntu Server 26.04 без рабочего стола, Ryzen 5 5500U, Vega 7, Vulkan, общая DDR4 16 ГБ и swap 32 ГБ. Доступ из Windows и с телефона по LAN после внедрения входа. Планируются внешний и управляемый sd-server, Qwen-Image 2.1 GGUF с ускоряющей LoRA на 4 шага, WAI Illustrious v8 и Janku v5 на SDXL. Совместимость и расход памяти требуют испытаний.
