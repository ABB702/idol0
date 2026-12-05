// 知识库 store：概览统计、首次构建状态与进度、重建、立即执行每日更新。
// 订阅 build_progress / update_status / update_failed / embedding_paused 事件。

import { defineStore } from "pinia";
import { ref } from "vue";
import {
  getBuildStatus,
  getKbOverview,
  rebuildKb,
  runUpdate,
  listUpdates,
} from "@/api/endpoints";
import { ApiError } from "@/api/client";
import type { BuildStatus, KbOverview, UpdateRun, UpdateRunRejectCode } from "@/api/types";
import { useEventsStore } from "./events";

export const useKnowledgeStore = defineStore("knowledge", () => {
  const overview = ref<KbOverview | null>(null);
  const overviewError = ref(false);
  const build = ref<BuildStatus | null>(null);
  const updates = ref<UpdateRun[]>([]);
  const embeddingPaused = ref(false);
  const updateFailed = ref<string | null>(null);

  let unsubs: (() => void)[] = [];

  async function loadOverview(): Promise<void> {
    overviewError.value = false;
    try {
      overview.value = await getKbOverview();
    } catch {
      overviewError.value = true;
      overview.value = null;
    }
  }

  async function loadBuild(): Promise<void> {
    build.value = await getBuildStatus();
  }

  async function loadUpdates(): Promise<void> {
    updates.value = (await listUpdates()).runs;
  }

  function subscribe(): void {
    if (unsubs.length) return;
    const events = useEventsStore();
    unsubs = [
      events.on("build_progress", () => void loadBuild()),
      events.on("update_status", () => void loadUpdates()),
      events.on("update_failed", (raw) => {
        updateFailed.value = ((raw as { reason?: string })?.reason) ?? "每日更新失败";
        void loadUpdates();
      }),
      events.on("embedding_paused", () => {
        embeddingPaused.value = true;
      }),
      events.on("model_state", (raw) => {
        const s = raw as { model?: string; state?: string };
        if (s.model === "bge-m3" && s.state === "已就绪") embeddingPaused.value = false;
      }),
    ];
  }

  function dispose(): void {
    unsubs.forEach((u) => u());
    unsubs = [];
  }

  async function rebuild(): Promise<void> {
    await rebuildKb();
    await loadBuild();
  }

  /** 立即执行每日更新；被拒绝时返回拒绝原因码，成功返回 null。 */
  async function triggerUpdate(): Promise<UpdateRunRejectCode | { code: UpdateRunRejectCode; completed_at?: string } | null> {
    try {
      await runUpdate();
      await loadUpdates();
      return null;
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        return { code: err.code as UpdateRunRejectCode, completed_at: err.detail?.completed_at as string | undefined };
      }
      throw err;
    }
  }

  return {
    overview,
    overviewError,
    build,
    updates,
    embeddingPaused,
    updateFailed,
    loadOverview,
    loadBuild,
    loadUpdates,
    subscribe,
    dispose,
    rebuild,
    triggerUpdate,
  };
});
