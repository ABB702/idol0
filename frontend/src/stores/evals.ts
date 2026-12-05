// 评测 store：手动触发评测、读取统计，并通过全局 eval_status 事件更新消息评测状态。

import { defineStore } from "pinia";
import { ref } from "vue";
import { evaluateMessage, getEvalStats } from "@/api/endpoints";
import type { EvalStats, Evaluation, EvaluationResultPayload } from "@/api/types";
import { useEventsStore } from "./events";

/** eval_status 事件载荷。 */
interface EvalStatusEvent {
  message_id: string;
  status: "running" | "completed" | "failed";
  result?: EvaluationResultPayload;
  attempts?: { failure_category: string }[];
}

export const useEvalsStore = defineStore("evals", () => {
  const stats = ref<EvalStats | null>(null);
  const loadingStats = ref(false);
  /** 消息 id → 最新评测状态（经事件实时更新）。 */
  const byMessage = ref<Record<string, Evaluation>>({});

  let unsub: (() => void) | null = null;

  function subscribe(): void {
    if (unsub) return;
    const events = useEventsStore();
    unsub = events.on("eval_status", (raw) => {
      const data = raw as EvalStatusEvent;
      if (!data?.message_id) return;
      const evaluation: Evaluation = { state: data.status };
      if (data.result) evaluation.result = data.result;
      byMessage.value = { ...byMessage.value, [data.message_id]: evaluation };
    });
  }

  function dispose(): void {
    unsub?.();
    unsub = null;
  }

  function get(messageId: string): Evaluation | undefined {
    return byMessage.value[messageId];
  }

  async function evaluate(messageId: string): Promise<void> {
    // 乐观置为 running，隐藏按钮
    byMessage.value = { ...byMessage.value, [messageId]: { state: "running" } };
    await evaluateMessage(messageId);
  }

  async function loadStats(): Promise<void> {
    loadingStats.value = true;
    try {
      stats.value = await getEvalStats();
    } finally {
      loadingStats.value = false;
    }
  }

  return { stats, loadingStats, byMessage, subscribe, dispose, get, evaluate, loadStats };
});
