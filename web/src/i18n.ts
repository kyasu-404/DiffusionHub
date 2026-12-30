import i18n from "i18next";
import { initReactI18next } from "react-i18next";
const ru = {
  online: "Сервер доступен",
  offline: "Нет связи",
  loading: "Подключение…",
  mock: "Режим симуляции",
  info: "Изображения создаются без нейросети. Все результаты отмечены DEMO.",
  unavailable: "Режим {{mode}} недоступен",
  settings: "Параметры",
  prompt: "Промпт",
  hint: "Опишите изображение, которое хотите создать…",
  sample: "Пример",
  example:
    "Сосновый лес на склоне горы, закатное небо в лиловых тонах, первые звёзды",
  profile: "Профиль модели",
  steps: "4 шага",
  start: "Сгенерировать",
  working: "Генерация…",
  result: "Результат",
  empty: "Здесь появится изображение",
  help: "Введите промпт и запустите генерацию",
  error: "Ошибка генерации. Проверьте подключение и повторите попытку.",
  save: "Скачать PNG",
  retry: "Повторить",
  failed: "Не удалось подключиться к серверу",
  alt: "Тестовый пейзаж DEMO",
};
const en: Record<keyof typeof ru, string> = {
  online: "Server online",
  offline: "Offline",
  loading: "Connecting…",
  mock: "Simulation mode",
  info: "Images are created without AI. All results are marked DEMO.",
  unavailable: "Mode {{mode}} is unavailable",
  settings: "Settings",
  prompt: "Prompt",
  hint: "Describe the image you want to create…",
  sample: "Example",
  example: "Pine forest on a mountainside, a violet sunset and the first stars",
  profile: "Model profile",
  steps: "4 steps",
  start: "Generate",
  working: "Generating…",
  result: "Result",
  empty: "Your image will appear here",
  help: "Enter a prompt and start generating",
  error: "Generation failed. Check your connection and try again.",
  save: "Download PNG",
  retry: "Retry",
  failed: "Could not connect to the server",
  alt: "DEMO landscape",
};
i18n.on("languageChanged", (lng) => {
  document.documentElement.lang = lng;
  localStorage.setItem("language", lng);
});
void i18n
  .use(initReactI18next)
  .init({
    resources: { ru: { translation: ru }, en: { translation: en } },
    lng: localStorage.getItem("language") || "ru",
    fallbackLng: "ru",
    interpolation: { escapeValue: false },
  });
