/**
 * The turn settings panel: one number field per stop/barge-in setting in `#turn-settings`.
 * An empty field follows the server; a typed value is stored in localStorage for the next visit.
 */
import { element } from "./ui";
import { SETTINGS, type Settings, inRange, pickSettings, settingsLine } from "./turn-settings";

export interface SettingsPanel {
  /** The overrides to connect with: the page URL, then the fields. */
  overrides(): ReturnType<typeof pickSettings>;
  setDisabled(disabled: boolean): void;
  /** Shows the server's values as placeholders, so an empty field shows what it will get. */
  showDefaults(defaults: Settings): void;
  /** Shows the values the current session runs with; undefined clears the line. */
  showEffective(settings: Settings | undefined): void;
}

export function mountSettingsPanel(): SettingsPanel {
  const toggle = element<HTMLButtonElement>("settings-toggle");
  const panel = element<HTMLElement>("turn-settings");
  const fields = element<HTMLDivElement>("turn-settings-fields");
  const reset = element<HTMLButtonElement>("settings-reset");
  const effective = element<HTMLSpanElement>("settings-effective");
  const inputs = new Map<string, HTMLInputElement>();
  const search = new URLSearchParams(location.search);
  const locked = new Set<string>();

  for (const spec of SETTINGS) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "number";
    input.min = String(spec.min);
    input.max = String(spec.max);
    input.step = String(spec.step);
    const fromUrl = search.get(spec.key);
    if (fromUrl !== null && fromUrl.trim() !== "" && inRange(spec, Number(fromUrl))) {
      locked.add(spec.key);
      input.value = String(Number(fromUrl));
      input.disabled = true;
      input.title = `地址里的 ${spec.key} 参数优先`;
    } else {
      const stored = localStorage.getItem(`turn-setting-${spec.key}`);
      if (stored !== null && stored.trim() !== "" && inRange(spec, Number(stored))) {
        input.value = String(Number(stored));
      } else {
        input.value = "";
        if (stored !== null) localStorage.removeItem(`turn-setting-${spec.key}`);
      }
    }
    input.addEventListener("change", () => {
      const value = Number(input.value);
      if (input.value === "" || !inRange(spec, value)) {
        input.value = "";
        localStorage.removeItem(`turn-setting-${spec.key}`);
      } else {
        localStorage.setItem(`turn-setting-${spec.key}`, String(value));
      }
    });
    label.append(spec.label, input);
    fields.append(label);
    inputs.set(spec.key, input);
  }
  reset.addEventListener("click", () => {
    for (const [key, input] of inputs) {
      if (!locked.has(key)) input.value = "";
      localStorage.removeItem(`turn-setting-${key}`);
    }
  });
  toggle.addEventListener("click", () => {
    const open = panel.hidden !== false;
    panel.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
  });

  return {
    overrides() {
      const stored: Record<string, string | null> = {};
      for (const [key, input] of inputs) stored[key] = input.value === "" ? null : input.value;
      return pickSettings("", stored);
    },
    setDisabled(disabled) {
      for (const [key, input] of inputs) input.disabled = disabled || locked.has(key);
      reset.disabled = disabled;
    },
    showDefaults(defaults) {
      for (const [key, input] of inputs) {
        if (key in defaults) input.placeholder = String(defaults[key]);
      }
    },
    showEffective(settings) {
      effective.textContent = settings ? `本次会话：${settingsLine(settings)}` : "";
    },
  };
}
