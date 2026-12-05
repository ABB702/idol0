// 本地模型 store：加载两个模型状态，订阅 model_state / model_progress 事件实时更新，
// 封装下载 / 暂停 / 继续 / 重新下载 / 重试加载 / 测试加载等操作。

import { defineStore } from "pinia";
import { computed, ref } from "vue";
import {
  listModels,
  modelDownload,
  modelPause,
  modelRedownload,
  modelReload,
  modelResume,
  modelSelftest,
} from "@/api/endpoints";
import type { ModelKey, ModelSelftestResult, ModelStatus } from "@/api/types";
import { useEventsStore } from "./events";

/** model_progress 事件载荷（下载 / 校验进度）。 */
export interface ModelProgress {
  model: ModelKey;
  phase?: string;
  downloaded_mb?: number;
  total_mb?: number;
  percent?: number;
  speed_mbps?: number;
  [key: string]: unknown;
}

export const useModelsStore = defineStore("models", () => {
  const statuses = ref<Record<string, ModelStatus>>({});
  const progress = ref<Record<string, ModelProgress>>({});
  const selftest = ref<Record<string, ModelSelftestResult>>({});
  let unsubState: (() => void) | null = null;
  let unsubProgress: (() => void) | null = null;

  const list = computed<ModelStatus[]>(() => Object.values(statuses.value));
  const embeddingReady = computed(() => statuses.value["bge-m3"]?.state === "已就绪");

  function upsert(status: ModelStatus): void {
    statuses.value = { ...statuses.value, [status.model]: status };
  }

  async function load(): Promise<void> {
    const res = await listModels();
    const map: Record<string, ModelStatus> = {};
    for (const s of res.models) map[s.model] = s;
    statuses.value = map;
  }

  function subscribe(): void {
    if (unsubState) return;
    const events = useEventsStore();
    unsubState = events.on("model_state", (raw) => {
      const s = raw as ModelStatus;
      if (s?.model) upsert(s);
    });
    unsubProgress = events.on("model_progress", (raw) => {
      const p = raw as ModelProgress;
      if (p?.model) progress.value = { ...progress.value, [p.model]: p };
    });
  }

  function dispose(): void {
    unsubState?.();
    unsubProgress?.();
    unsubState = null;
    unsubProgress = null;
  }

  async function download(key: ModelKey, source?: string): Promise<void> {
    const r = await modelDownload(key, source);
    upsert(r.model);
  }
  async function pause(key: ModelKey): Promise<void> {
    upsert((await modelPause(key)).model);
  }
  async function resume(key: ModelKey, source?: string): Promise<void> {
    upsert((await modelResume(key, source)).model);
  }
  async function redownload(key: ModelKey, source?: string): Promise<void> {
    upsert((await modelRedownload(key, source)).model);
  }
  async function reload(key: ModelKey): Promise<void> {
    upsert((await modelReload(key)).model);
  }
  async function runSelftest(key: ModelKey): Promise<void> {
    const r = await modelSelftest(key);
    selftest.value = { ...selftest.value, [key]: r };
  }

  return {
    statuses,
    progress,
    selftest,
    list,
    embeddingReady,
    load,
    subscribe,
    dispose,
    download,
    pause,
    resume,
    redownload,
    reload,
    runSelftest,
  };
});
