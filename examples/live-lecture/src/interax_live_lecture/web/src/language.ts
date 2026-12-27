const COPY: Record<string, string> = {
  "想学点什么？": "What would you like to learn?",
  "点下方麦克风直接开口，任何主题都能现场画图讲解": "Tap the microphone to explore any topic with live illustrations.",
  "“用生活例子讲讲线性回归”": "“Explain linear regression with everyday examples”",
  "“画图解释梯度下降”": "“Illustrate how gradient descent works”",
  "“从零入门贝叶斯定理”": "“Introduce Bayes’ theorem from scratch”",
  "课程与讲义": "Courses and materials",
  "关闭课程与讲义": "Close courses and materials",
  "讲义": "Materials",
  "Interax 智能讲课": "Interax Live Lecture",
  "Interax · 智能讲课": "Interax · Live Lecture",
  "上传讲义": "Upload material",
  "讲课控制": "Lecture controls",
  "回到讲课": "Return to lecture",
  "回到正在讲的那一页": "Return to the page being narrated",
  "重讲这页": "Repeat page",
  "讲这页": "Explain page",
  "这一页再讲一遍": "Explain this page again",
  "从这一页开始讲": "Start from this page",
  "这页暂时无法开讲，可以先浏览课件。": "This page cannot be narrated yet. You can still browse it.",
  "讲解中": "Narrating",
  "已暂停": "Paused",
  "等你回答": "Waiting for your answer",
  "讲完了": "Finished",
  "回答中": "Answering",
  "在听你说": "Listening to you",
  "正在写下一页": "Writing the next page",
  "（正在讲）": "(Narrating)",
  "预加载课程": "Course previews",
  "勾选要用作讲课素材的课程。点击课程查看动画。": "Select courses to preload their materials. Open a course to preview its animations.",
  "正在读取课程…": "Loading courses…",
  "暂无可预加载的课程": "No courses available",
  "没有匹配的动画": "No matching animations",
  "关闭动画预览": "Close animation preview",
  "当前服务未开放讲义上传": "Material uploads are unavailable",
  "现在读不了文件，稍后再试。": "Unable to read the file. Try again later.",
  "课程素材": "Course materials",
  "‹ 全部课程": "‹ All courses",
  "搜动画标题": "Search animation titles",
  "动画预览": "Animation preview",
  "想让老师讲它，连接后直接说这个标题就行。": "To hear an explanation, connect and say this animation’s title.",
  "点一门课看里面的动画。勾上“预加载”的课是讲课的素材：吻合的直接用，接近的在它基础上现场改编，没有的现场生成。": "Open a course to preview its animations. English lessons use newly generated pages.",
  "把这门课的动画作为讲课的预加载素材": "Use this course’s animations as lecture materials",
  "预加载": "Preload",
  "不预加载素材": "No materials preloaded",
};

export const lectureLanguage = {
  title: "Interax · 智能讲课",
  roots: ".lecture-resources, .html-lecture-state, .lecture-courses-toggle",
  translate(text: string): string {
    return COPY[text] ?? text
      .replace(/^连接中断，正在自动重连（第 (\d+) \/ (\d+) 次）…$/, "Connection lost. Reconnecting (attempt $1 of $2)…")
      .replace(/^自动重连 (\d+) 次均未成功。请检查网络后点击“开始通话”。$/, "Reconnection failed after $1 attempts. Check your network and click “Start call”.")
      .replace(/^已选 (\d+)$/, "$1 selected")
      .replace(/^支持 (.+) 讲义$/, (_, formats: string) => "Supported files: " + formats.replaceAll("、", ", "))
      .replace(/^正在读《(.+)》，扫描件可能需要更久…$/, "Reading $1… Scanned files may take longer.")
      .replace(/^正在读《(.+)》…$/, "Reading $1…")
      .replace(/^文件太大，最多 (\d+) MB。$/, "File too large. Maximum size: $1 MB.")
      .replace(/ · (\d+) 页(?= ·)/, " · $1 pages")
      .replace(/ · (\d+) 字(?= ·|$)/, " · $1 characters")
      .replace(/ · (\d+) 页是识别出来的，可能有错字/, " · $1 OCR pages may contain errors")
      .replace(/ · 太长，只读了前面一部分/, " · Only the first part was read")
      .replace(/ · 待通话接通后发送$/, " · Will send when connected")
      .replace(/^已写好 1 页，后面的还在写$/, "1 page ready. More are being prepared")
      .replace(/^已写好 (\d+) 页，后面的还在写$/, "$1 pages ready. More are being prepared")
      .replace(/^(\d+) 个动画$/, "$1 animations")
      .replace(/^(\d+) 步$/, "$1 steps")
      .replace(/^(.+) · (\d+) 个动画$/, "$1 · $2 animations")
      .replace(/^预加载 (.+)$/, "Preload $1")
      .replace(/^未加载课程：(\d+) 门课可选，不选则每一页都现场画$/, "No courses are preloaded. Pages will be generated as needed.")
      .replace(/^已预加载 (\d+) 门：讲课以这些课的素材为底$/, "$1 courses preloaded as lecture materials.");
  },
};
