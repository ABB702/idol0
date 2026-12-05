// 执行轨迹 store：按需加载某条消息的执行轨迹（路由、检索查询、命中、rerank 分数、各步耗时）。

import { defineStore } from "pinia";
import { ref } from "vue";
import { getTrace } from "@/api/endpoints";
import type { TraceResponse } from "@/api/types";

export const useTraceStore = defineStore("trace", () => {
  const visible = ref(false);
  const loading = ref(false);
  const trace = ref<TraceResponse | null>(null);

  async function open(messageId: string): Promise<void> {
    visible.value = true;
    loading.value = true;
    trace.value = null;
    try {
      trace.value = await getTrace(messageId);
    } finally {
      loading.value = false;
    }
  }

  function close(): void {
    visible.value = false;
  }

  return { visible, loading, trace, open, close };
});
