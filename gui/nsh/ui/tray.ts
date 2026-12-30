import type { TrayOptions, WindowRef } from "nsh/desktop";
import type { TranslationKey } from "nsh/i18n";

export function createTrayOptions(
  window: Pick<WindowRef, "show" | "focus">,
  rescanSongs: () => void,
  translate: (key: TranslationKey) => string,
): TrayOptions {
  const showWindow = () => {
    window.show();
    window.focus();
  };

  return {
    tooltip: "Zeedle NSH",
    onClick: showWindow,
    menu: [
      { label: translate("Show window"), onSelect: showWindow },
      {
        label: translate("Rescan songs"),
        onSelect: rescanSongs,
      },
      { type: "separator" },
      { label: translate("Exit"), role: "quit" },
    ],
  };
}
