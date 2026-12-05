// 全局事件 store：订阅后端 GET /events SSE，把事件分发给各监听者。
// 事件类型：model_state、model_progress、build_progress、update_status、
// update_failed、report_ready、eval_status、log_write_failed、embedding_paused。

import { defineStore } from "pinia";
import { ref, shallowRef } from "vue";
import { openSse } from "@/api/client";

export type GlobalEventType =
  | "model_state"
  | "model_progress"
  | "build_progress"
  | "update_status"
  | "update_failed"
  | "report_ready"
  | "eval_status"
  | "log_write_failed"
  | "embedding_paused";

type Listener = (data: unknown) => void;

export const useEventsStore = defineStore("events", () => {
  const connected = ref(false);
  const listeners = new Map<string, Set<Listener>>();
  const abortRef = shallowRef<AbortController | null>(null);
  let running = false;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;

  function on(type: GlobalEventType, cb: Listener): () => void {
    let set = listeners.get(type);
    if (!set) {
      set = new Set();
      listeners.set(type, set);
    }
    set.add(cb);
    return () => set?.delete(cb);
  }

  function emit(type: string, data: unknown): void {
    listeners.get(type)?.forEach((cb) => {
      try {
        cb(data);
      } catch (err) {
        console.error(`事件处理器出错（${type}）：`, err);
      }
    });
  }

  async function loop(): Promise<void> {
    while (running) {
      const controller = new AbortController();
      abortRef.value = controller;
      try {
        const stream = await openSse("/events", { signal: controller.signal });
        connected.value = true;
        for await (const evt of stream) {
          let data: unknown = null;
          try {
            data = evt.data ? JSON.parse(evt.data) : null;
          } catch {
            data = evt.data;
          }
          emit(evt.event, data);
        }
      } catch (err) {
        if (controller.signal.aborted) return;
        // 其他错误：进入退避重连
      } finally {
        connected.value = false;
      }
      if (!running) return;
      // 断开后 2 秒重连
      await new Promise<void>((resolve) => {
        retryTimer = setTimeout(resolve, 2000);
      });
    }
  }

  function start(): void {
    if (running) return;
    running = true;
    void loop();
  }

  function stop(): void {
    running = false;
    if (retryTimer) {
      clearTimeout(retryTimer);
      retryTimer = null;
    }
    abortRef.value?.abort();
    abortRef.value = null;
    connected.value = false;
  }

  return { connected, on, start, stop };
});
