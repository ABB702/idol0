// 后端状态 store：订阅 Electron 注入的后端状态（启动中 / 就绪 / 启动失败 / 断开），
// 展示已耗时秒数、失败类别与数据库连接信息。纯浏览器开发时轮询 /health 作为回退。

import { defineStore } from "pinia";
import { ref } from "vue";
import { getBridge, type BackendPhase, type BackendStatus } from "@/api/bridge";
import { getHealth } from "@/api/endpoints";

export const useBackendStore = defineStore("backend", () => {
  const phase = ref<BackendPhase>("starting");
  const elapsedSeconds = ref(0);
  const failureCategory = ref<string | undefined>(undefined);
  const db = ref<BackendStatus["db"] | undefined>(undefined);
  const logWriteOk = ref(true);

  let unsub: (() => void) | null = null;
  let pollTimer: ReturnType<typeof setInterval> | null = null;
  let devStart = 0;

  function apply(status: BackendStatus): void {
    phase.value = status.phase;
    elapsedSeconds.value = status.elapsedSeconds;
    failureCategory.value = status.failureCategory;
    db.value = status.db;
  }

  async function pollHealth(): Promise<void> {
    try {
      const health = await getHealth();
      logWriteOk.value = health.log_write_ok;
      db.value = { ...health.db };
      // 后端已响应即视为就绪；db.ok 由 StartupSplash 单独展示。
      phase.value = "ready";
    } catch {
      phase.value = "starting";
      elapsedSeconds.value = Math.floor((Date.now() - devStart) / 1000);
    }
  }

  /** 初始化：Electron 下订阅桥接事件，浏览器下轮询 /health。 */
  function init(): void {
    const bridge = getBridge();
    if (bridge) {
      unsub = bridge.onBackendStatus(apply);
      return;
    }
    // 开发回退
    devStart = Date.now();
    void pollHealth();
    pollTimer = setInterval(pollHealth, 1000);
  }

  function dispose(): void {
    unsub?.();
    unsub = null;
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  async function retryStart(): Promise<void> {
    const bridge = getBridge();
    if (bridge) {
      phase.value = "starting";
      await bridge.retryBackend();
    } else {
      devStart = Date.now();
      await pollHealth();
    }
  }

  async function retryDb(): Promise<void> {
    const bridge = getBridge();
    if (bridge) await bridge.retryDb();
    else await pollHealth();
  }

  async function viewLogs(): Promise<string[]> {
    return (await getBridge()?.getBackendLogs()) ?? [];
  }

  return {
    phase,
    elapsedSeconds,
    failureCategory,
    db,
    logWriteOk,
    init,
    dispose,
    retryStart,
    retryDb,
    viewLogs,
  };
});
