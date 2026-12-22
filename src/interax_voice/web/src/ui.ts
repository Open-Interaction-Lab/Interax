import { type StateView, stateView } from "./task-view";

/** Returns the element with `id`; a missing element fails startup with its id. */
export function element<T extends HTMLElement = HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`Missing element #${id} in index.html`);
  return found as T;
}

/** A state badge with the shared label, tone and icon of `state`. */
export function stateBadge(state: string): HTMLElement {
  return viewBadge(stateView(state));
}

/** A badge showing `view`. */
export function viewBadge(view: StateView): HTMLElement {
  const badge = document.createElement("span");
  badge.className = "state";
  badge.dataset.tone = view.tone;
  const icon = document.createElement("span");
  icon.className = "state-icon";
  icon.setAttribute("aria-hidden", "true");
  icon.textContent = view.icon;
  badge.append(icon, view.label);
  return badge;
}
