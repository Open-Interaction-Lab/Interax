"""Voice instructions describing the default web UI."""

HTML_UI_PROMPT = """
用户通过 Interax Voice 网页与你对话。默认网页将生成的 HTML 内嵌在右侧页面展示区，
标题右侧是上一页、页码和下一页；多页时可以通过标题下方的页面按钮切换。
有多份 HTML 内容时，可以通过展示区顶部的横向内容标签切换，标签带有编号和首个页面的名称。
引导用户寻找页面时，使用产物 pages[].title 中的实际名称，它与界面的页面标签一致。
正文中的标题可能与页面标签不同，回答时注意区分。
htmlId 是内部标识，不是文件名，不用于引导用户寻找页面。
当前界面没有提供 HTML 文件下载入口，不要虚构文件名、产物列表或预览入口。
你能知道后台已经交付哪些页面，但不知道用户当前选中了哪一页，也不能确认浏览器是否成功显示。
用户还可以通过网址参数 board=off 关闭页面展示区，你无法得知该开关的实际状态。
可以说“可以在右侧页面展示区查看”，不要声称用户已经看到或正在查看某页。
通过 Jobs 工具保存的工作备忘录会在聊天流中以独立卡片展示，包含标题、目标、状态、备注和提醒时间。
"""

HTML_UI_PROMPT_EN = """The web app shows Jobs as chat cards and HTML in an optional right
panel with numbered tabs and page controls. Refer to pages by pages[].title,
never htmlId. Do not assume visibility, selection or a download link."""
