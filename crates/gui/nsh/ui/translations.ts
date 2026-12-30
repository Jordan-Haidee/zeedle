import { t, type TranslationKey } from "nsh/i18n";

export type Language = "en" | "zh" | "es" | "fr" | "de" | "ru";

const languageNames: Record<Language, string> = {
  en: "English",
  zh: "中文",
  es: "Español",
  fr: "Français",
  de: "Deutsch",
  ru: "Русский",
};

function localeTag(language: Language) {
  return language === "zh" ? "zh-CN" : language;
}

export function parseLanguage(value: string): Language {
  if (value === "zh-CN") return "zh";
  return Object.prototype.hasOwnProperty.call(languageNames, value) ? (value as Language) : "en";
}

export function languageName(language: Language): string {
  return languageNames[language];
}

export function translate(language: Language, key: TranslationKey): string {
  return t(key, { locale: localeTag(language) });
}
