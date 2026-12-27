/** The courses a deployment has ready-made animations for, and which of them a learner loaded. */

export interface CourseClip {
  id: string;
  title: string;
  steps: number;
  // Whether the server has a small picture of it.
  pictured: boolean;
}

export interface Course {
  id: string;
  title: string;
  // The course's animations, when the server can show them; empty otherwise.
  clips: CourseClip[];
}

type Request = (url: string) => Promise<Response>;

/** The courses the server offers; none when it offers none or cannot be asked. */
export async function offeredCourses(endpoint: string, request: Request = (url) => fetch(url)): Promise<Course[]> {
  try {
    const response = await request(endpoint);
    if (!response.ok) return [];
    const answer = await response.json() as { courses?: Partial<Course>[] };
    return (Array.isArray(answer.courses) ? answer.courses : []).map((course) => ({
      id: String(course.id), title: String(course.title), clips: course.clips ?? [],
    }));
  } catch {
    return [];
  }
}

/** The line under the list: what a lecture will draw its animations from. */
export function coursesNote(loaded: readonly string[], offered: readonly Course[]): string {
  return loaded.length === 0
    ? `未加载课程：${offered.length} 门课可选，不选则每一页都现场画`
    : `已预加载 ${loaded.length} 门：讲课以这些课的素材为底`;
}

/** The animations of a course whose title holds what was typed, however it is cased. */
export function matchingClips(clips: readonly CourseClip[], typed: string): CourseClip[] {
  const wanted = typed.trim().toLowerCase();
  return clips.filter((clip) => clip.title.toLowerCase().includes(wanted));
}

export function mountCoursePicker(
  drawer: HTMLElement,
  onPreview: (open: boolean) => void,
  onSelection: () => void,
) {
  drawer.innerHTML = `
    <section data-course-shelf>
      <h3>预加载课程</h3>
      <p class="course-hint">勾选要用作讲课素材的课程。点击课程查看动画。</p>
      <ul class="course-rows" data-course-options></ul>
      <p class="course-note" data-course-note role="status"></p>
    </section>
    <section data-course-inside hidden>
      <button type="button" class="button button-small" data-course-back>‹ 全部课程</button>
      <h3 data-course-name></h3>
      <input class="course-search" type="search" placeholder="搜动画标题" aria-label="搜动画标题" />
      <ul class="course-rows clip-grid" data-course-clips></ul>
    </section>
    <dialog class="clip-preview" aria-labelledby="lecture-clip-title">
      <header class="shell-panel-heading">
        <h2 id="lecture-clip-title"></h2>
        <button type="button" class="shell-icon" aria-label="关闭动画预览">×</button>
      </header>
      <iframe title="动画预览" src="about:blank" sandbox="allow-scripts" referrerpolicy="no-referrer"></iframe>
    </dialog>
  `;
  const shelf = drawer.querySelector<HTMLElement>("[data-course-shelf]")!;
  const inside = drawer.querySelector<HTMLElement>("[data-course-inside]")!;
  const back = inside.querySelector<HTMLButtonElement>("[data-course-back]")!;
  const courseName = inside.querySelector<HTMLElement>("[data-course-name]")!;
  const search = inside.querySelector<HTMLInputElement>("input")!;
  const clips = inside.querySelector<HTMLElement>("[data-course-clips]")!;
  const list = shelf.querySelector<HTMLElement>("[data-course-options]")!;
  const note = shelf.querySelector<HTMLElement>("[data-course-note]")!;
  const preview = drawer.querySelector("dialog")!;
  const previewTitle = preview.querySelector("h2")!;
  const previewFrame = preview.querySelector("iframe")!;
  const previewClose = preview.querySelector("button")!;
  const selected = new Set<string>();
  let offered: Course[] = [];
  let lastCourse: HTMLButtonElement | null = null;
  let activeCourse: string | null = null;
  let activeClip: string | null = null;
  let revision = 0;
  const language = () => document.documentElement.lang.startsWith("zh") ? "zh" : "en";
  const materialUrl = (path: string) => {
    const url = new URL(path, location.href);
    url.searchParams.set("language", language());
    return url.href;
  };
  note.textContent = "正在读取课程…";

  previewClose.onclick = () => preview.close();
  preview.onclose = () => {
    previewFrame.src = "about:blank";
    activeClip = null;
    onPreview(false);
  };
  back.onclick = () => {
    activeCourse = null;
    inside.hidden = true;
    shelf.hidden = false;
    lastCourse?.focus();
  };

  function pictureOf(clip: CourseClip | undefined): HTMLElement {
    if (!clip?.pictured) {
      const placeholder = document.createElement("span");
      placeholder.className = "clip-picture";
      return placeholder;
    }
    const picture = document.createElement("img");
    picture.className = "clip-picture";
    picture.alt = "";
    picture.loading = "lazy";
    picture.src = materialUrl(`lecture/clips/${encodeURIComponent(clip.id)}/picture`);
    return picture;
  }

  function showInside(course: Course): void {
    activeCourse = course.id;
    courseName.textContent = language() === "en"
      ? `${course.title} · ${course.clips.length} animations`
      : `${course.title} · ${course.clips.length} 个动画`;
    search.value = "";
    const filter = () => {
      const matches = matchingClips(course.clips, search.value);
      clips.replaceChildren(...matches.map((clip) => {
        const row = document.createElement("li");
        const open = document.createElement("button");
        open.type = "button";
        open.className = "clip-card";
        open.onclick = () => {
          activeClip = clip.id;
          previewTitle.textContent = clip.title;
          previewFrame.src = materialUrl(`lecture/clips/${encodeURIComponent(clip.id)}`);
          preview.showModal();
          onPreview(true);
        };
        const name = document.createElement("span");
        name.textContent = clip.title;
        const steps = document.createElement("small");
        steps.textContent = language() === "en" ? `${clip.steps} steps` : `${clip.steps} 步`;
        open.append(pictureOf(clip), name, steps);
        row.append(open);
        return row;
      }));
      if (matches.length === 0) {
        const empty = document.createElement("li");
        empty.textContent = "没有匹配的动画";
        clips.append(empty);
      }
    };
    search.oninput = filter;
    filter();
    shelf.hidden = true;
    inside.hidden = false;
    search.focus();
  }

  function renderNotes(): void {
    note.textContent = offered.length ? coursesNote([...selected], offered) : "暂无可预加载的课程";
  }

  async function refresh(): Promise<void> {
    const current = ++revision;
    const courses = await offeredCourses(materialUrl("lecture/courses"));
    if (current !== revision) return;
    offered = courses;
    list.replaceChildren();
    for (const course of offered) {
      const row = document.createElement("li");
      const open = document.createElement("button");
      open.type = "button";
      open.className = "course-card";
      open.disabled = course.clips.length === 0;
      open.onclick = () => {
        lastCourse = open;
        showInside(course);
      };
      const name = document.createElement("span");
      name.textContent = course.title;
      open.append(pictureOf(course.clips.find((clip) => clip.pictured)), name);
      const label = document.createElement("label");
      label.className = "course-load";
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = selected.has(course.id);
      box.setAttribute("aria-label", `预加载 ${course.title}`);
      box.onchange = () => {
        if (box.checked) selected.add(course.id);
        else selected.delete(course.id);
        renderNotes();
        onSelection();
      };
      label.append(box, "预加载");
      row.append(open, label);
      list.append(row);
    }
    renderNotes();
    const course = offered.find(({ id }) => id === activeCourse);
    if (course) showInside(course);
    const clip = offered.flatMap(({ clips }) => clips).find(({ id }) => id === activeClip);
    if (clip && preview.open) {
      previewTitle.textContent = clip.title;
      previewFrame.src = materialUrl(`lecture/clips/${encodeURIComponent(clip.id)}`);
    }
  }
  document.addEventListener("interax-language-change", () => {
    void refresh().then(onSelection);
  });
  void refresh();
  return {
    selected: () => offered.map(({ id }) => id).filter((id) => selected.has(id)),
    syncPreview(open: boolean): void {
      if (!open && preview.open) preview.close();
    },
  };
}
