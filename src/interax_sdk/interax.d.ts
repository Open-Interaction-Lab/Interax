export interface CommandOptions { signal?: AbortSignal }
export interface SessionDescriptor {
  sessionId: string;
  skill: string | null;
  agentType: "streaming" | "coding";
  application: string | null;
  title: string;
  createdAt: string;
  updatedAt: string;
  statusUrl: string;
  filesUrl: string;
}
export interface ApplicationDescriptor {
  name: string;
  description: string;
  agentType: "streaming" | "coding";
  skill: string | null;
  capabilities: { mcpServers: string[]; shell: boolean; computerUse: boolean };
  metadata: Record<string, unknown>;
}
export interface QuickEvent {
  type: string;
  data?: Record<string, unknown>;
  output?: string;
  message?: string;
}
export interface StatusSnapshot {
  session: Record<string, unknown> & { session_id: string; status_seq: number; schema_version: 3 };
  status_seq: number;
  requests: (Record<string, unknown> & {
    request_id: string;
    state: string;
    abstract: string;
    answer: string | null;
  })[];
  plan_items: Record<string, unknown>[];
  configuration: Record<string, unknown>[];
  items: Record<string, unknown>[];
  actions: Record<string, unknown>[];
  renderboard: BoardStatus;
}
export interface PageStatus {
  pageid: number;
  title: string;
  abstract: string;
  status: "active" | "deleted";
  index: number;
  html_path: string;
  item_ids: string[];
  html: string | null;
  role: "shell" | "content";
  state_version: number;
  selected_items: [string, number][];
  canvas: {
    allow_overlap: boolean;
    width: number;
    height: number;
    padding: number;
    gap: number;
    max_items: number | null;
  } | null;
}
export interface BoardStatus {
  enabled: boolean;
  mode: "single" | "multi";
  current_pageid: number;
  pages: PageStatus[];
  item_ids: string[];
}
export interface RevisionPreview {
  id: string;
  item_id: string;
  pageid: number;
  revision: number;
  title: string;
  abstract: string;
  content: string | null;
  hidden: boolean;
  deleted: boolean;
  bounds: PageItemState["bounds"];
  z_index: number;
  auto_focus: boolean;
}
export interface PageItemState {
  item_id: string;
  title: string;
  revision: number | string;
  bounds: { x: number; y: number; width: number; height: number } | null;
  hidden: boolean;
  z_index: number;
  auto_focus: boolean;
  html: string;
}
export interface PageState {
  page_id: number;
  canvas: {
    allow_overlap: boolean;
    width: number;
    height: number;
    padding: number;
    gap: number;
    max_items: number | null;
  } | null;
  items: PageItemState[];
  signature: string;
}
export class StatusFormatError extends Error {}
export function parseStatus(text: string): StatusSnapshot;
export function revisionPreview(item: Record<string, unknown>, revision: number): RevisionPreview;
export function parsePageHtml(html: string): PageState;
export function preparePageUpdate(html: string, preview?: RevisionPreview | null): PageState;
export class PageRenderer {
  constructor(frame: HTMLIFrameElement, options?: { timeoutMs?: number });
  readonly assetBase: string | null;
  render(options: {
    identity: string;
    html: string;
    preview?: RevisionPreview | null;
    assetBase?: string;
  }): Promise<void>;
  clear(): void;
}
export function scaleCanvas(frame: HTMLIFrameElement, canvas: PageState["canvas"]): void;
export class InteraxError extends Error { status: number }
export class InteraxClient {
  constructor(options?: { baseUrl?: string; fetch?: typeof fetch; headers?: Record<string, string> });
  createSession(options?: {
    skill?: string;
    application?: string;
    agentType?: "streaming" | "coding";
  }, command?: CommandOptions): Promise<SessionControl>;
  applications(options?: CommandOptions): Promise<ApplicationDescriptor[]>;
  session(sessionId: string): SessionControl;
  listSessions(options?: CommandOptions): Promise<SessionDescriptor[]>;
  openSession(sessionId: string, options?: CommandOptions): Promise<SessionControl>;
  quickSession(goal: string, options?: CommandOptions & {
    onEvent?: (event: QuickEvent) => void | Promise<void>;
    application?: string;
  }): Promise<string>;
}
export class SessionControl {
  readonly sessionId: string;
  readonly statusUrl: string;
  readonly filesUrl: string;
  fileUrl(relativePath: string): string;
  delegate(goal: string, options?: CommandOptions): Promise<{ delegationId: string }>;
  restoreItem(itemId: string, revision: number, options?: CommandOptions):
    Promise<{ activeRevision: number }>;
  close(options?: CommandOptions): Promise<void>;
  readonly renderboard: {
    rollbackItem(pageId: number, itemId: string, revision: number, options?: CommandOptions):
      Promise<{ activeRevision: number }>;
  };
}
