// 聊天 store：会话管理、消息流式渲染、停止 / 重试、强制检索开关、输入校验。
//
// 流式：发送后打开 SSE，按事件更新占位 assistant 消息；首片段尽快显示，
// token 用 requestAnimationFrame 批量合并写入，避免频繁重渲染。

import { defineStore } from "pinia";
import { ref } from "vue";
import {
  createConversation as apiCreate,
  deleteConversation as apiDelete,
  listConversations,
  listMessages,
  renameConversation as apiRename,
  retryMessage,
  sendMessage,
  stopMessage,
} from "@/api/endpoints";
import { ApiError } from "@/api/client";
import type { SseEvent } from "@/api/sse";
import type { Citation, Conversation, Message } from "@/api/types";

const MAX_MESSAGE_LEN = 8000;

export class MessageTooLong extends Error {}
export class MessageEmpty extends Error {}

/** 本地消息视图模型：在后端 Message 基础上加流式临时字段。 */
export interface ChatMessage extends Partial<Message> {
  id: string;
  role: "user" | "assistant";
  content: string;
  status: Message["status"];
  answer_path: Message["answer_path"];
  retrieval_status: Message["retrieval_status"];
  citations: Citation[];
  error_category: string | null;
  error_message: string | null;
  /** 正在流式生成中 */
  streaming?: boolean;
}

export const useChatStore = defineStore("chat", () => {
  const conversations = ref<Conversation[]>([]);
  const activeId = ref<string | null>(null);
  const messages = ref<ChatMessage[]>([]);
  const forceRetrieval = ref(false);
  const generatingId = ref<string | null>(null);
  const loadingMessages = ref(false);

  let abort: AbortController | null = null;
  // token 批量合并缓冲
  let pendingDelta = "";
  let rafHandle: number | null = null;
  let streamingTarget: ChatMessage | null = null;

  function validate(text: string): string {
    const trimmed = text.trim();
    if (trimmed.length === 0) throw new MessageEmpty("消息不能为空");
    if (trimmed.length > MAX_MESSAGE_LEN) throw new MessageTooLong(`消息长度不能超过 ${MAX_MESSAGE_LEN} 字符`);
    return trimmed;
  }

  async function loadConversations(): Promise<void> {
    const res = await listConversations();
    conversations.value = res.conversations;
  }

  async function selectConversation(id: string): Promise<void> {
    activeId.value = id;
    forceRetrieval.value = false; // 切换会话时重置（需求）
    loadingMessages.value = true;
    try {
      const res = await listMessages(id);
      messages.value = res.messages.map(toChatMessage);
    } finally {
      loadingMessages.value = false;
    }
  }

  async function newConversation(): Promise<Conversation> {
    const conv = await apiCreate();
    conversations.value = [conv, ...conversations.value];
    await selectConversation(conv.id);
    return conv;
  }

  async function rename(id: string, title: string): Promise<void> {
    const updated = await apiRename(id, title);
    const idx = conversations.value.findIndex((c) => c.id === id);
    if (idx >= 0) conversations.value[idx] = updated;
  }

  async function remove(id: string): Promise<void> {
    await apiDelete(id);
    conversations.value = conversations.value.filter((c) => c.id !== id);
    if (activeId.value === id) {
      activeId.value = null;
      messages.value = [];
    }
  }

  function toChatMessage(m: Message): ChatMessage {
    return {
      ...m,
      citations: m.citations ?? [],
      error_category: m.error_category,
      error_message: m.error_message,
    };
  }

  function flushDelta(): void {
    if (streamingTarget && pendingDelta) {
      streamingTarget.content += pendingDelta;
      pendingDelta = "";
    }
    rafHandle = null;
  }

  function scheduleFlush(): void {
    if (rafHandle != null) return;
    if (typeof requestAnimationFrame === "function") {
      rafHandle = requestAnimationFrame(flushDelta);
    } else {
      flushDelta();
    }
  }

  async function consumeStream(stream: AsyncGenerator<SseEvent>): Promise<void> {
    for await (const evt of stream) {
      const data = evt.data ? JSON.parse(evt.data) : {};
      handleEvent(evt.event, data);
    }
    // 流结束：确保最后的缓冲写入
    flushDelta();
  }

  function handleEvent(type: string, data: Record<string, unknown>): void {
    const target = streamingTarget;
    if (!target) return;
    switch (type) {
      case "meta":
        // assistant_message_id 用于回填真实 id（替换临时占位 id）
        if (typeof data.assistant_message_id === "string") {
          target.id = data.assistant_message_id;
          generatingId.value = target.id;
        }
        break;
      case "route":
        target.answer_path = data.route === "simple" ? "direct" : "kb";
        break;
      case "retrieval":
        target.retrieval_status = (data.status as Message["retrieval_status"]) ?? null;
        break;
      case "token":
        pendingDelta += String((data as { delta?: string }).delta ?? "");
        scheduleFlush();
        break;
      case "citations":
        target.citations = (data.items as Citation[]) ?? [];
        break;
      case "done":
        flushDelta();
        target.status = (data.status as Message["status"]) ?? "completed";
        target.answer_path = (data.answer_path as Message["answer_path"]) ?? target.answer_path;
        target.retrieval_status = (data.retrieval_status as Message["retrieval_status"]) ?? target.retrieval_status;
        target.streaming = false;
        break;
      case "error":
        flushDelta();
        target.status = "failed";
        target.error_category = (data.category as string) ?? "其他错误";
        target.error_message = (data.message as string) ?? "回复生成失败";
        target.streaming = false;
        break;
    }
  }

  async function send(text: string): Promise<void> {
    if (!activeId.value) throw new Error("请先选择会话");
    const content = validate(text);
    const userMsg: ChatMessage = {
      id: `local-user-${Date.now()}`,
      role: "user",
      content,
      status: "completed",
      answer_path: null,
      retrieval_status: null,
      citations: [],
      error_category: null,
      error_message: null,
    };
    const assistantMsg: ChatMessage = {
      id: `local-asst-${Date.now()}`,
      role: "assistant",
      content: "",
      status: "generating",
      answer_path: null,
      retrieval_status: null,
      citations: [],
      error_category: null,
      error_message: null,
      streaming: true,
    };
    messages.value.push(userMsg, assistantMsg);
    await runStream(assistantMsg, () => sendMessage(activeId.value!, content, forceRetrieval.value, abort!.signal));
  }

  async function retry(failedId: string): Promise<void> {
    const idx = messages.value.findIndex((m) => m.id === failedId);
    if (idx < 0) return;
    const target = messages.value[idx];
    target.content = "";
    target.status = "generating";
    target.error_category = null;
    target.error_message = null;
    target.citations = [];
    target.streaming = true;
    await runStream(target, () => retryMessage(failedId, abort!.signal));
  }

  async function runStream(
    target: ChatMessage,
    opener: () => Promise<AsyncGenerator<SseEvent>>,
  ): Promise<void> {
    abort = new AbortController();
    streamingTarget = target;
    generatingId.value = target.id;
    try {
      const stream = await opener();
      await consumeStream(stream);
    } catch (err) {
      flushDelta();
      target.streaming = false;
      if (err instanceof DOMException && err.name === "AbortError") {
        target.status = target.status === "generating" ? "interrupted" : target.status;
      } else if (err instanceof ApiError) {
        target.status = "failed";
        target.error_category = err.code;
        target.error_message = err.message;
      } else {
        target.status = "failed";
        target.error_category = "network";
        target.error_message = "与后端的连接中断";
      }
    } finally {
      streamingTarget = null;
      generatingId.value = null;
      abort = null;
      // 流结束后刷新会话列表（更新最后更新时间排序）
      void loadConversations();
    }
  }

  async function stop(): Promise<void> {
    const id = generatingId.value;
    if (!id) return;
    // 优先调用后端停止接口（保存部分内容），再中断本地流。
    if (!id.startsWith("local-")) {
      try {
        await stopMessage(id);
      } catch {
        /* 忽略 */
      }
    }
    abort?.abort();
  }

  return {
    conversations,
    activeId,
    messages,
    forceRetrieval,
    generatingId,
    loadingMessages,
    validate,
    loadConversations,
    selectConversation,
    newConversation,
    rename,
    remove,
    send,
    retry,
    stop,
    MAX_MESSAGE_LEN,
  };
});
