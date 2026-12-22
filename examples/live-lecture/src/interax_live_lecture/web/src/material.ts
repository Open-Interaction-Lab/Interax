/** A learner's own material: the server reads the file, the lecture is told its text. */

export interface Material {
  name: string;
  text: string;
  pages: number | null;
  ocrPages: number;
  truncated: boolean;
}

type Request = (url: string, init?: RequestInit) => Promise<Response>;

const UNREADABLE = "现在读不了文件，稍后再试。";

/** What was read, in one line beside the upload button. */
export function materialNote(material: Material): string {
  return [
    material.name,
    material.pages === null ? "" : `${material.pages} 页`,
    `${material.text.length} 字`,
    material.ocrPages ? `${material.ocrPages} 页是识别出来的，可能有错字` : "",
    material.truncated ? "太长，只读了前面一部分" : "",
  ].filter(Boolean).join(" · ");
}

/**
 * GET offers supported files and their size limit ({enabled, accept, maxBytes}).
 * POST with the file as the body answers with a Material, or with {error} to show the learner.
 */
export function materialReader(endpoint: string, request: Request = (url, init) => fetch(url, init)) {
  let limit = Infinity;
  let accept = ".pdf";
  return {
    get accept(): string {
      return accept;
    },
    async offered(): Promise<boolean> {
      try {
        const response = await request(endpoint);
        if (!response.ok) return false;
        const offer = await response.json() as {
          enabled?: boolean; maxBytes?: number; accept?: string;
        };
        limit = Number(offer.maxBytes) || Infinity;
        accept = offer.accept || ".pdf";
        return Boolean(offer.enabled);
      } catch {
        return false;
      }
    },
    async read(file: File): Promise<Material> {
      if (file.size > limit) throw new Error(`文件太大，最多 ${Math.floor(limit / 1048576)} MB。`);
      let response: Response;
      try {
        response = await request(`${endpoint}?name=${encodeURIComponent(file.name)}`, {
          method: "POST", headers: { "Content-Type": file.type || "application/octet-stream" },
          body: file,
        });
      } catch {
        throw new Error(UNREADABLE);
      }
      const answer = await response.json().catch(() => ({})) as Partial<Material> & { error?: string };
      if (!response.ok || typeof answer.text !== "string") throw new Error(answer.error || UNREADABLE);
      return {
        name: answer.name ?? file.name, text: answer.text, pages: answer.pages ?? null,
        ocrPages: answer.ocrPages ?? 0, truncated: Boolean(answer.truncated),
      };
    },
  };
}

export function mountMaterialUpload(container: HTMLElement, onRead: () => void) {
  const reader = materialReader(new URL("lecture/material", location.href).href);
  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.hidden = true;
  const button = document.createElement("button");
  button.className = "button button-small";
  button.type = "button";
  button.textContent = "上传讲义";
  button.disabled = true;
  button.onclick = () => fileInput.click();
  const note = document.createElement("p");
  note.className = "course-note";
  note.setAttribute("role", "status");
  container.append(fileInput, button, note);
  let pending: Material | null = null;
  let hasUpload = false;

  void reader.offered().then((offered) => {
    if (!offered) {
      button.hidden = true;
      note.textContent = "当前服务未开放讲义上传";
      return;
    }
    fileInput.accept = reader.accept;
    button.title = `支持 ${reader.accept.split(",").join("、")} 讲义`;
    button.disabled = false;
  });

  fileInput.onchange = async () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (!file) return;
    button.disabled = true;
    note.textContent = `正在读《${file.name}》…`;
    const slow = /\.pdf$/i.test(file.name) ? window.setTimeout(() => {
      note.textContent = `正在读《${file.name}》，扫描件可能需要更久…`;
    }, 3000) : undefined;
    try {
      pending = await reader.read(file);
      hasUpload = true;
      note.textContent = `${materialNote(pending)} · 待通话接通后发送`;
      onRead();
    } catch (error) {
      note.textContent = error instanceof Error ? error.message : String(error);
    } finally {
      clearTimeout(slow);
      button.disabled = false;
    }
  };

  return {
    hasUpload: () => hasUpload,
    pending: () => pending,
    markSent(): void {
      if (!pending) return;
      note.textContent = materialNote(pending);
      pending = null;
    },
  };
}
